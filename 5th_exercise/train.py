from nn import MLP
import matplotlib.pyplot as plt
from pathlib import Path

assets_dir = Path(__file__).resolve().parent / "assets_5"
assets_dir.mkdir(exist_ok=True)

xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
ys = [1.0, -1.0, -1.0, 1.0]

model = MLP(3, [4, 4, 1])
print(f"Parameters: {len(model.parameters())}")

lr = 0.01
loss_history=[]
for step in range(100):
    ypred = [model(x) for x in xs]
    loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))
    loss_history.append(loss.data)
    model.zero_grad()
    loss.backward()

    for p in model.parameters():
        p.data -= lr * p.grad

    if step % 10 == 0 or step == 49:
        print(f"Step {step:2d} | loss = {loss.data:.6f}")

print("\nFinal predictions vs targets:")
for pred, target in zip(ypred, ys):
    print(f"  pred={pred.data:+.4f} | target={target:+.1f}")

plt.figure()
plt.plot(loss_history,linewidth=2)
plt.xlabel("step")
plt.ylabel("loss")
plt.grid(True)
plt.savefig(assets_dir / "loss_curve_attemp2.png", dpi=150, bbox_inches="tight")
plt.show()
