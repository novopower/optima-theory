export const names = [
  "Gradient Descent",
  "Heavy Ball",
  "Nesterov",
  "Adam",
  "AdaGrad",
];
export const colors = ["#5adfff", "#ffab55", "#b79aff", "#ff739e", "#92ee78"];
export const scenes = ["Himmelblau", "Rosenbrock", "Quadratic", "LRP"];
export const starts = [
  [0.2, -0.6],
  [-1.2, 1],
  [3.5, 1.9],
  [3.3, 0],
];
export const rates = [0.015, 0.001, 0.07, 1 / 9];
export const domains = [
  [-5, 5, -5, 5],
  [-2, 2, -1, 3],
  [-4, 4, -4, 4],
  [-4, 4, -4, 4],
];
export function field(s: number, x: number, y: number) {
  switch (s) {
    case 0: {
      const a = x * x + y - 11,
        b = x + y * y - 7;
      return [a * a + b * b, 4 * x * a + 2 * b, 2 * a + 4 * y * b];
    }
    case 1: {
      const a = y - x * x;
      return [(1 - x) ** 2 + 100 * a * a, 2 * (x - 1) - 400 * x * a, 200 * a];
    }
    case 2:
      return [0.5 * (x * x + 16 * y * y), x, 16 * y];
    default:
      return x < 1
        ? [12.5 * x * x, 25 * x, 0]
        : x <= 2
          ? [0.5 * x * x + 24 * x - 12, x + 24, 0]
          : [12.5 * x * x - 24 * x + 36, 25 * x - 24, 0];
  }
}
export const steps = 240;
export function run(
  s: number,
  id: number,
  lr: number,
  beta: number,
  start = starts[s],
) {
  let x = start.slice(),
    v = [0, 0],
    m = [0, 0],
    q = [0, 0];
  const path: number[][] = [];
  for (let t = 1; t <= steps + 1; t++) {
    const [f] = field(s, x[0], x[1]);
    if (!Number.isFinite(f) || f > 1e12) break;
    path.push([...x, f]);
    const z = x.map((a, j) => (id === 2 ? a + beta * v[j] : a));
    const g = field(s, z[0], z[1]).slice(1);
    x = x.map((a, j) => {
      const d = g[j];
      switch (id) {
        case 1:
        case 2:
          v[j] = beta * v[j] - lr * d;
          return a + v[j];
        case 3:
          m[j] = 0.9 * m[j] + 0.1 * d;
          q[j] = 0.999 * q[j] + 0.001 * d * d;
          return (
            a -
            (lr * (m[j] / (1 - 0.9 ** t))) /
              (Math.sqrt(q[j] / (1 - 0.999 ** t)) + 1e-8)
          );
        case 4:
          q[j] += d * d;
          return a - (lr * d) / (Math.sqrt(q[j]) + 1e-8);
        default:
          return a - lr * d;
      }
    });
  }
  return path;
}
