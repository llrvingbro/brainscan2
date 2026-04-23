import sys
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_routing import ScanConfig, compute_geometry_stats, scan_prompt
from adaptive_routing.deepseek_api import (
    estimate_usage_cost_usd,
    parse_chat_completion_payload,
)
from adaptive_routing.experiments import (
    _summarize,
    build_prompt_for_mode,
    resolve_scan_prompt,
)


class DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __call__(
        self,
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    ):
        ids = [3 + (ord(ch) % 50) for ch in text][:max_length]
        if not ids:
            ids = [1]
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
        }

    def decode(self, token_ids, skip_special_tokens=True):
        filtered = []
        for token_id in token_ids:
            if skip_special_tokens and token_id in {self.pad_token_id, self.eos_token_id}:
                continue
            filtered.append(str(int(token_id)))
        return " ".join(filtered)


def check_geometry_direction() -> None:
    torch.manual_seed(7)
    basis = torch.linspace(-1.0, 1.0, 64).unsqueeze(0)
    coefficients = torch.linspace(-2.0, 2.0, 8).unsqueeze(1)
    clear = coefficients @ basis
    clear = clear + 0.005 * torch.randn_like(clear)
    chaotic = torch.randn(8, 64)

    clear_stats = compute_geometry_stats(clear, top_k=2, metric="tail_ratio")
    chaotic_stats = compute_geometry_stats(chaotic, top_k=2, metric="tail_ratio")
    if chaotic_stats.metrics["gcs"] <= clear_stats.metrics["gcs"]:
        raise AssertionError(
            f"Expected chaotic GCS > clear GCS, got {chaotic_stats.metrics['gcs']:.4f} <= {clear_stats.metrics['gcs']:.4f}."
        )


def check_random_model_scan() -> None:
    config = GPT2Config(
        vocab_size=128,
        n_positions=64,
        n_ctx=64,
        n_embd=48,
        n_layer=4,
        n_head=4,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = GPT2LMHeadModel(config)
    model.eval()
    tokenizer = DummyTokenizer()
    result = scan_prompt(
        model=model,
        tokenizer=tokenizer,
        prompt="Test the hidden state scan.",
        config=ScanConfig(max_new_tokens=6, top_k=2),
        device=torch.device("cpu"),
    )

    assert len(result.generated_token_ids) == 6
    assert result.geometry.feature_matrix.shape[0] == 6
    assert 0.0 <= result.metrics["tail_ratio"] <= 1.0
    assert 0.0 <= result.metrics["spectral_entropy"] <= 1.0


def check_prompt_and_fixed_thresholds() -> None:
    sample = {"prompt": "raw prompt", "scan_prompt": "aligned scan prompt"}
    assert resolve_scan_prompt(sample) == "aligned scan prompt"
    cot_prompt = build_prompt_for_mode("What is 2 + 2?", scan_prompt_mode="cot")
    assert "step by step" in cot_prompt
    assert "Final answer:" in cot_prompt

    records = [
        {
            "label": "incorrect",
            "gcs": 0.9,
            "mean_token_probability": 0.2,
            "latency_ms": 1.0,
            "is_correct": False,
        },
        {
            "label": "correct",
            "gcs": 0.1,
            "mean_token_probability": 0.9,
            "latency_ms": 1.0,
            "is_correct": True,
        },
    ]
    summary = _summarize(
        records,
        fixed_gcs_threshold=0.5,
        fixed_low_confidence_threshold=0.5,
        threshold_source="self_check",
    )
    fixed = summary["pairwise"]["fixed_thresholds"]
    assert fixed["gcs"]["balanced_accuracy"] == 1.0
    assert fixed["low_confidence"]["balanced_accuracy"] == 1.0




def check_deepseek_helpers() -> None:
    payload = {
        "model": "deepseek-chat",
        "choices": [{"message": {"content": "Final answer: 4"}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
    }
    parsed = parse_chat_completion_payload(payload, latency_ms=12.5)
    assert parsed.content == "Final answer: 4"
    assert parsed.prompt_tokens == 1000
    assert parsed.completion_tokens == 500
    assert parsed.total_tokens == 1500
    assert round(estimate_usage_cost_usd(1000, 500, input_price_per_1m=1.0, output_price_per_1m=2.0), 6) == 0.002

def main() -> None:
    check_geometry_direction()
    check_random_model_scan()
    check_prompt_and_fixed_thresholds()
    check_deepseek_helpers()
    print("Self-check passed.")


if __name__ == "__main__":
    main()
