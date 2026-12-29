import math


def softmax_derivative(x: list[float]) -> list[list[float]]:
  # 1. Compute numerically stable softmax
  max_x = max(x)
  exp_x = [math.exp(val - max_x) for val in x]
  sum_exp = sum(exp_x)
  s = [e / sum_exp for e in exp_x]

  # 2. Build the Jacobian matrix J
  n = len(s)
  jacobian = []
  for i in range(n):
    row = []
    for j in range(n):
      if i == j:
        row.append(round(s[i] * (1 - s[i]), 4))
      else:
        row.append(round(-s[i] * s[j], 4))
    jacobian.append(row)

  return jacobian