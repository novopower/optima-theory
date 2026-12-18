import source from "./reference.py?raw";
import { names, starts, scenes } from "./math.ts";
export function theory(zh: boolean, s: number, lr: number, beta: number) {
  const t = (a: string, b: string) => (zh ? b : a);
  const formulas = [
    "(x² + y − 11)² + (x + y² − 7)²",
    "(1 − x)² + 100(y − x²)²",
    "(x² + 16y²)/2",
    "12.5x² − 12[(x−1)₊² − (x−2)₊²]",
  ];
  const tips = [
    t(
      "Four global minima. The same start can lead to different valleys.",
      "四个全局极小点，同一起点也可能通向不同谷底。",
    ),
    t(
      "The narrow curved valley makes steep steps unstable.",
      "狭长弯曲的谷底让大步长容易失稳。",
    ),
    t(
      "GD multiplies y by 1 − 16α each step. Stability requires 0 < α < 1/8.",
      "梯度下降每步将 y 乘以 1 − 16α，稳定需要 0 < α < 1/8。",
    ),
    t(
      "Lessard–Recht–Packard (2016). The positive part is max(0,u). This 1D function is extruded for display. With α=1/9 and β=4/9, Heavy Ball from rest at 3.3 approaches the cycle 792/1225 → −2208/1225 → 2592/1225 → …",
      "Lessard–Recht–Packard（2016）反例。正部指 max(0,u)。一维函数沿纵深平铺显示。取 α=1/9、β=4/9，从 3.3 静止出发，重球法趋于循环 792/1225 → −2208/1225 → 2592/1225 → …",
    ),
  ];
  const rules = [
    "x′ = x − αg(x)",
    "v′ = βv − αg(x), x′ = x + v′",
    "z = x + βv, v′ = βv − αg(z), x′ = x + v′",
    "x′ = x − α m̂ / (√v̂ + ε)",
    "G′ = G + g², x′ = x − αg / (√G′ + ε)",
  ];
  const notes = zh
    ? [
        "沿负梯度走一步。",
        "惯性保留上一步的方向，可能越过谷底。",
        "先向前看，再计算梯度。",
        "对一阶矩和二阶原始矩做偏差修正，衰减率为 0.9 和 0.999。",
        "累计各坐标的梯度平方，逐渐缩小步长。",
      ]
    : [
        "Step downhill.",
        "Inertia can overshoot the minimum.",
        "Evaluate the gradient at the lookahead point.",
        "Bias-correct the first and second raw moments with decay 0.9 and 0.999.",
        "Accumulate squared gradients to shrink coordinate steps.",
      ];
  return (
    "<h3>" +
    scenes[s] +
    "</h3><pre>f = " +
    formulas[s] +
    "</pre><p>" +
    tips[s] +
    "</p><p>" +
    t(
      "g = ∇f, ε = 10⁻⁸. Colors show compressed, capped loss. Paths are drawn on top. The plot clips to [10⁻¹², 10⁴]. Nonfinite loss or loss above 10¹² stops a run. Shared α is for comparison, not a tuned benchmark.",
      "g = ∇f，ε = 10⁻⁸。曲面高度和颜色经压缩并封顶，轨迹置顶。曲线显示范围为 [10⁻¹², 10⁴]。损失非有限或超过 10¹² 时停止。统一学习率用于观察，未对各算法单独调优。",
    ) +
    "</p>" +
    names
      .map(
        (a, i) =>
          "<h3>" +
          i +
          " · " +
          a +
          "</h3><pre>" +
          rules[i] +
          "</pre><p>" +
          notes[i] +
          "</p>",
      )
      .join("") +
    "<h3>Python · NumPy</h3><pre>" +
    source.replaceAll("&", "&amp;").replaceAll("<", "&lt;") +
    "\\nfor method in range(5):\\n    print(list(solve(" +
    s +
    ", method, [" +
    starts[s] +
    "], " +
    lr +
    ", " +
    beta +
    "))[-1])</pre>"
  );
}
