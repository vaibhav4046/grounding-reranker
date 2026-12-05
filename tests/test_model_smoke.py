"""CPU smoke test: tiny random encoder, one forward pass and one training step. No downloads."""
import torch
import transformers

from grounding.model import CrossEncoder


def _tiny_model():
    cfg = transformers.BertConfig(
        vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=64,
    )
    return CrossEncoder("tiny-random-bert", config=cfg)


def _batch(n=4, seq=16):
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1, 100, (n, seq), generator=g)
    mask = torch.ones_like(ids)
    mask[0, 10:] = 0  # one padded row
    return ids, mask, torch.tensor([1.0, 0.0, 1.0, 0.0])


def test_forward_returns_one_logit_per_pair():
    torch.manual_seed(0)
    model = _tiny_model().eval()
    ids, mask, _ = _batch()
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=mask)
    assert logits.shape == (4,)
    assert torch.isfinite(logits).all()


def test_one_train_step_updates_weights_and_lowers_loss_on_same_batch():
    torch.manual_seed(0)
    model = _tiny_model()
    ids, mask, y = _batch()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    lossf = torch.nn.BCEWithLogitsLoss()
    head_before = model.head[1].weight.detach().clone()

    model.eval()  # disable dropout so the before/after losses are comparable
    loss0 = lossf(model(input_ids=ids, attention_mask=mask), y)
    opt.zero_grad()
    loss0.backward()
    assert all(p.grad is not None for p in model.head.parameters())
    opt.step()
    with torch.no_grad():
        loss1 = lossf(model(input_ids=ids, attention_mask=mask), y)

    assert torch.isfinite(loss0) and torch.isfinite(loss1)
    assert not torch.equal(head_before, model.head[1].weight)
    assert loss1.item() < loss0.item()
