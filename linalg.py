from typing import Self
import math


class Vector:
    def __init__(self, components):
        self.components = components
        self.dimension = len(components)

    def __add__(self, other: Self):
        assert self.dimension == other.dimension, (
            "Vectors must be of the same dimension"
        )
        return Vector(
            [self.components[i] + other.components[i] for i in range(self.dimension)]
        )

    def __sub__(self, other: Self):
        assert self.dimension == other.dimension, (
            "Vectors must be of the same dimension"
        )

        return Vector(
            [self.components[i] - other.components[i] for i in range(self.dimension)]
        )

    def __mul__(self, scale: int | float):
        return Vector([self.components[i] * scale for i in range(self.dimension)])

    def dot(self, other: Self):
        assert self.dimension == other.dimension, (
            "Vectors must be of the same dimension"
        )

        out = sum(
            self.components[i] * other.components[i]
            for i in range(len(self.components))
        )

        return out

    @property
    def magnitude(self):
        return sum(self.components[i] ** 2 for i in range(len(self.components))) ** 0.5

    def get_normalized(self):
        mag = self.magnitude
        return Vector([self.components[i] / mag for i in range(len(self.components))])

    def cosine_similarity(self, other: Self):
        assert self.dimension == other.dimension, (
            "Vectors must be of the same dimension"
        )

        cosine = self.dot(other) / (self.magnitude * other.magnitude)
        return cosine

    def __repr__(self):
        return f"Vector({self.components})"

    def project(self, other: Self):
        scalar = self.dot(other) / other.dot(other)
        final = Vector(
            [scalar * other.components[i] for i in range(len(other.components))]
        )
        return final

    def angle_between(self, other: Self):
        rad = math.acos(self.dot(other) / (self.magnitude * other.magnitude))
        return rad * 180 / math.pi


class Matrix:
    def __init__(self, rows):
        self.rows: list[list[int]] = [list(row) for row in rows]
        self.shape = (len(self.rows), len(self.rows[0]))  # no of rows, no of columns

        assert all(len(row) == self.shape[1] for row in self.rows)

    def __matmul__(self, other: Self | Vector):
        if isinstance(other, Vector):
            # row into each column of matrix
            assert len(other.components) == self.shape[1], "shape dont match"
            output = []
            for row in range(self.shape[0]):  # the x axis
                output.append(
                    sum(
                        self.rows[row][j] * other.components[j]
                        for j in range(self.shape[1])
                    )
                )
            return Vector(output)

        assert self.shape[1] == other.shape[0], (
            "shape dont match"
        )  # no of columns in self matrix == no of rows in other matrx

        new_matrix = []
        for row in range(self.shape[0]):
            new_row = []
            for column in range(other.shape[1]):
                new_row.append(
                    sum(
                        self.rows[row][j] * other.rows[j][column]
                        for j in range(self.shape[1])
                    )
                )

            new_matrix.append(new_row)

        return Matrix(new_matrix)

    def transpose(self):
        new_matrix = []
        no_of_rows = self.shape[1]
        no_of_coloumns = self.shape[0]

        for row in range(no_of_rows):  # this acts as column of original set
            new_row = []
            for column in range(no_of_coloumns):
                new_row.append(self.rows[column][row])
            new_matrix.append((new_row))

        return Matrix(new_matrix)

    def __repr__(self):
        return f"Matrix({self.rows})"

    def __mul__(self, other: Self | int | float):
        if isinstance(other, Matrix):
            assert self.shape == other.shape

            new_matrix = []

            for row in range(self.shape[0]):
                new_matrix.append(
                    [
                        self.rows[row][col] * other.rows[row][col]
                        for col in range(self.shape[1])
                    ]
                )

            return Matrix(new_matrix)
        new_matrix = []

        for row in range(self.shape[0]):
            new_matrix.append(
                [self.rows[row][col] * other for col in range(self.shape[1])]
            )

        return Matrix(new_matrix)

    def __add__(self, other: Self):
        assert self.shape == other.shape

        new_matrix = []

        for row in range(self.shape[0]):
            new_matrix.append(
                [
                    self.rows[row][col] + other.rows[row][col]
                    for col in range(self.shape[1])
                ]
            )

        return Matrix(new_matrix)

    def __sub__(self, other: Self):
        assert self.shape == other.shape

        new_matrix = []

        for row in range(self.shape[0]):
            new_matrix.append(
                [
                    self.rows[row][col] - other.rows[row][col]
                    for col in range(self.shape[1])
                ]
            )

        return Matrix(new_matrix)

    @staticmethod
    def identity(size):
        return Matrix([1 if i == j else 0 for i in range(size)] for j in range(size))

    def is_square_matrix(self):
        return self.shape[0] == self.shape[1]

    def trace(self):
        assert self.is_square_matrix()

        return sum(self.rows[i][i] for i in range(self.shape[0]))


def minor_matrix(matrix: Matrix, blocked_row: int, blocked_col: int):
    assert matrix.is_square_matrix()

    minor = []

    for idx, row in enumerate(matrix.rows):
        if idx == blocked_row:
            continue

        minor.append([col for i, col in enumerate(row) if i != blocked_col])

    return Matrix(minor)


def determinant(matrix: Matrix):
    assert matrix.is_square_matrix()

    if matrix.shape[0] == 1:
        return matrix.rows[0][0]

    if matrix.shape[0] == 2:
        return (
            matrix.rows[0][0] * matrix.rows[1][1]
            - matrix.rows[1][0] * matrix.rows[0][1]
        )

    # ill take the top first row and just take that out and take rest of the matrix
    ans = 0

    for blocked_col in range(matrix.shape[1]):
        remaining_matrix = minor_matrix(matrix, 0, blocked_col)

        sign = -1 if blocked_col % 2 != 0 else 1

        ans += matrix.rows[0][blocked_col] * determinant(remaining_matrix) * sign

    return ans


def cofactor(matrix: Matrix):
    assert matrix.is_square_matrix()

    new_matrix = []

    for row in range(matrix.shape[0]):
        new_row = []
        for col in range(matrix.shape[1]):
            sign = 1 if (row + col) % 2 == 0 else -1
            new_row.append(determinant(minor_matrix(matrix, row, col)) * sign)

        new_matrix.append(new_row)

    return Matrix(new_matrix)


def adjoint(matrix: Matrix):
    return cofactor(matrix).transpose()


def inverse(matrix: Matrix):
    det = determinant(matrix)

    assert det != 0, "INVALID FOR INVERSE"

    inv = adjoint(matrix) * (1 / det)

    return inv


def eigenvalue_2x2(A: Matrix):
    assert A.is_square_matrix() and A.shape[0] == 2
    trace = A.trace()
    det = determinant(A)
    lambda1 = (trace + math.sqrt((trace**2) - 4 * det)) / 2
    lambda2 = (trace - math.sqrt((trace**2) - 4 * det)) / 2

    return lambda1, lambda2


def eigenvector_2x2(mat: Matrix):
    lambda1, lambda2 = eigenvalue_2x2(mat)

    def handle_value(value):
        A1 = mat - (Matrix.identity(2) * value)

        a = A1.rows[0][0]
        b = A1.rows[0][1]

        if a == 0 and b != 0:
            return Matrix([[1], [0]])

        if a == 0 and b == 0:
            a = A1.rows[1][0]
            b = A1.rows[1][1]

        if a == 0 and b != 0:
            return Matrix([[1], [0]])

        if a == 0 and b == 0:
            return Matrix([[1], [1]])

        y = 1
        x = -(b / a) * y

        return Matrix([[x], [y]])

    return handle_value(lambda1), handle_value(lambda2)


# broadcasting The rule in one line: dimensions are compatible for broadcasting if they're equal, or one of them is 1 (which gets stretched to match).


def gram_schmid(vectors: list[Vector]):
    parsed_vectors = []

    current_vec_idx = 0  # index of orthonormal vector
    j = 0  # which original vector

    R = []  # rows -> no of u's cols -> no of vecotrs
    r_values = {}

    for current_vec_idx, vector in enumerate(vectors):
        current_vec = Vector(vector.components[:])  # make a clone

        for parsed_vec_index, vec in enumerate(parsed_vectors):
            current_vec = current_vec - (vec * vector.dot(vec))
            r_values[(parsed_vec_index, current_vec_idx)] = vector.dot(vec)

        if current_vec.magnitude > 1e-10:
            final_vec = current_vec.get_normalized()
            r_values[(len(parsed_vectors), current_vec_idx)] = current_vec.magnitude
            parsed_vectors.append(final_vec)

    Q = Matrix([vec.components[:] for vec in parsed_vectors]).transpose()

    R = [[0 for i in range(len(vectors))] for j in range(len(parsed_vectors))]

    for (row, column), val in r_values.items():
        R[row][column] = val

    return Q, R
