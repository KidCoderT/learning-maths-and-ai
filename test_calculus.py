from aiscratch.mymath.calculus import (
    gradient_descent,
    numerical_derivative,
    numerical_gradient,
)

# --- numerical_derivative: f(x) = x^2, f'(x) = 2x ---
f1 = lambda x: x**2
print("d/dx(x^2) at x=3:", numerical_derivative(f1, 3))  # expect ~6
print("d/dx(x^2) at x=0:", numerical_derivative(f1, 0))  # expect ~0
print("d/dx(x^2) at x=-2:", numerical_derivative(f1, -2))  # expect ~-4

# --- numerical_derivative: f(x) = x^3, f'(x) = 3x^2 ---
f2 = lambda x: x**3
print("\nd/dx(x^3) at x=2:", numerical_derivative(f2, 2))  # expect ~12
print("d/dx(x^3) at x=-1:", numerical_derivative(f2, -1))  # expect ~3

# --- numerical_gradient: f(x,y) = x^2*y + y^3, grad = (2xy, x^2 + 3y^2) ---
f3 = lambda p: p[0] ** 2 * p[1] + p[1] ** 3

print("\ngrad(f3) at (1,2):", numerical_gradient(f3, [1, 2]))  # expect ~(4, 13)
print("grad(f3) at (2,-1):", numerical_gradient(f3, [2, -1]))  # expect ~(-4, 7)
print("grad(f3) at (0,0):", numerical_gradient(f3, [0, 0]))  # expect ~(0, 0)

# --- numerical_gradient: f(x,y,z) = x^2 + y^2 + z^2, grad = (2x, 2y, 2z) ---
f4 = lambda p: p[0] ** 2 + p[1] ** 2 + p[2] ** 2

print("\ngrad(f4) at (1,2,3):", numerical_gradient(f4, [1, 2, 3]))  # expect ~(2, 4, 6)

# --- gradient_descent: f(x) = (x-3)^2, true minimum at x=3 ---
f5 = lambda p: (p[0] - 3) ** 2
print("\ngradient_descent(f5, [10]):", gradient_descent(f5, [10]))  # expect ~[3.0]

# --- gradient_descent: f(x,y) = (x-1)^2 + (y+2)^2, true minimum at (1,-2) ---
f6 = lambda p: (p[0] - 1) ** 2 + (p[1] + 2) ** 2
print(
    "gradient_descent(f6, [0,0]):", gradient_descent(f6, [0, 0])
)  # expect ~[1.0, -2.0]

# --- gradient_descent: further start point, more steps needed to fully converge ---
print(
    "gradient_descent(f5, [-50], steps=200):",
    gradient_descent(f5, [-50], steps=200),
)  # expect ~[3.0]
