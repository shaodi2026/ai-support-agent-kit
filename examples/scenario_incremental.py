"""Scenario 6: live knowledge-base update without a full rebuild.

Run: python3 examples/scenario_incremental.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_support_agent_kit import IncrementalIndex, Responder

index = IncrementalIndex()
index.add_document("shipping.md", "# Shipping\n\nStandard shipping takes 3 to 5 business days after your order ships.", source="shipping.md")
index.add_document("returns.md", "# Returns\n\nYou can return an unused item within 30 days of delivery for an exchange.", source="returns.md")
agent = Responder.from_index(index)

print("Before:", agent.answer("How long does standard shipping take?").text)
touched = agent.update_document(
    "shipping.md",
    "# Shipping\n\nStandard shipping takes 4 to 6 business days after your order ships.",
)
print(f"update touched {touched} chunk(s); corpus still {index.chunk_count} chunks")
print("After:", agent.answer("How long does standard shipping take?").text)

with tempfile.TemporaryDirectory() as tmp:
    path = index.save(Path(tmp) / "index.json")
    loaded = IncrementalIndex.load(path)
    print(f"saved+reloaded: {len(loaded)} documents, {loaded.chunk_count} chunks")
    print("Reloaded answer:", Responder.from_index(loaded).answer("How long does standard shipping take?").text)
