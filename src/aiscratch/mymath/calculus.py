def numerical_derivative(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)


def numerical_gradient(f, point, h=1e-5):
    vector = []
    # central difference

    for i in range(len(point)):
        p_clone_h = list(point)
        p_clone_l = list(point)
        p_clone_h[i] += h
        p_clone_l[i] -= h

        vector.append((f(p_clone_h) - f(p_clone_l)) / (2 * h))

    return vector


def gradient_descent(f, start, lr=0.1, steps=100):
    current_point = list(start)
    for step in range(steps):
        grad = numerical_gradient(f, current_point)

        points = current_point[:]
        for i in range(len(points)):
            points[i] = points[i] - lr * grad[i]

        current_point = points

    return current_point
