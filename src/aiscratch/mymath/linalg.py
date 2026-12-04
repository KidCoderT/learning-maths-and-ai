import math
import random
from typing import Self

EPS = 1e-12  # anything smaller than this counts as 0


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

    def __mul__(self, scale: float):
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
        scalar = self.dot(other) / (other.magnitude**2)
        final = Vector(
            [scalar * other.components[i] for i in range(len(other.components))]
        )
        return final

    def angle_between(self, other: Self):
        rad = math.acos(self.dot(other) / (self.magnitude * other.magnitude))
        return rad * 180 / math.pi

    @staticmethod
    def rand(dim: int) -> Vector:
        return Vector([random.random() for _ in range(dim)])


class Matrix:
    def __init__(self, rows):
        self.rows: list[list[int | float]] = [list(row) for row in rows]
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
            new_matrix.append(new_row)

        return Matrix(new_matrix)

    def __repr__(self):
        return f"Matrix({self.rows})"

    def __mul__(self, other: Self | float):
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

    # --- the 3 elementary row operations (these change the matrix in place) ---

    def scale_row(self, row: int, scale_factor: float):
        # cR_i
        self.rows[row] = [x * scale_factor for x in self.rows[row]]

    def add_row_to_row(self, added_to: int, added_what: int, multiplier: float = 1):
        # R_i + cR_j
        self.rows[added_to] = [
            a + b * multiplier
            for a, b in zip(self.rows[added_to], self.rows[added_what])
        ]

    def exchange_rows(self, row1: int, row2: int):
        # R_i <-> R_j
        assert row1 != row2, "you can't exchange a row with itself dummy"
        self.rows[row1], self.rows[row2] = self.rows[row2], self.rows[row1]

    # Get the vectors
    def row_vectors(self) -> list[Vector]:
        return [Vector(r) for r in self.rows]

    def col_vectors(self) -> list[Vector]:
        cols = [[self.rows[i][c] for i in range(self.shape[0])] for c in range(self.shape[1])]
        return [Vector(c) for c in cols]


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

        if current_vec.magnitude > EPS:
            final_vec = current_vec.get_normalized()
            r_values[(len(parsed_vectors), current_vec_idx)] = current_vec.magnitude
            parsed_vectors.append(final_vec)

    Q = Matrix([vec.components[:] for vec in parsed_vectors]).transpose()

    R = [[0 for i in range(len(vectors))] for j in range(len(parsed_vectors))]

    for (row, column), val in r_values.items():
        R[row][column] = val

    return Q, R


def gauss_elimination(m: Matrix) -> tuple[Matrix, list[tuple[int, int]]]:
    """Row-reduce to REF. Returns the REF matrix and the (row, col) of every pivot."""
    matrix = Matrix(m.rows)  # copy, don't touch the original
    pivots = []
    current_level = 0  # the row we're placing the next pivot in

    for i in range(matrix.shape[1]):  # go through the columns from the left
        # STEP 1: find every row (from current_level down) with a non-zero entry in column i
        found_levels = [
            j
            for j in range(current_level, matrix.shape[0])
            if abs(matrix.rows[j][i]) > EPS
        ]

        if not found_levels:
            continue  # entire column is 0, nothing to do

        # STEP 2: put the row with the largest value at the top.
        # That way the multiplier in step 3 is <= 1 and doesn't blow up.
        largest_level = max(found_levels, key=lambda l: abs(matrix.rows[l][i]))

        if largest_level != current_level:
            matrix.exchange_rows(largest_level, current_level)

        if current_level in found_levels:
            found_levels.remove(current_level)

        # STEP 3: make every entry below the pivot 0
        for remaining_idx in found_levels:
            matrix.add_row_to_row(
                remaining_idx,
                current_level,
                multiplier=-matrix.rows[remaining_idx][i]
                / matrix.rows[current_level][i],
            )
            matrix.rows[remaining_idx][i] = 0  # kill rounding errors

        pivots.append((current_level, i))

        # STEP 4: cover this row, move to the next one
        current_level += 1
        if current_level >= matrix.shape[0]:
            break  # I'm done

    return matrix, pivots


def gauss_elim_to_rref(m: Matrix) -> Matrix:
    """REF first, then scale pivots to 1 and clear above them."""
    matrix, pivots = gauss_elimination(m)

    for row, col in pivots:
        # STEP 5: scale the row so the pivot is 1
        matrix.scale_row(row, 1 / matrix.rows[row][col])

        # STEP 6: make every other entry in the pivot column 0
        for idx in range(matrix.shape[0]):
            if idx != row and abs(matrix.rows[idx][col]) > EPS:
                matrix.add_row_to_row(idx, row, multiplier=-matrix.rows[idx][col])

    return matrix


def is_linearly_independent(vectors: list[Vector]) -> bool:
    n = len(vectors)
    mat = Matrix(list(map(list, zip(*(v.components for v in vectors)))))
    _, piv = gauss_elimination(mat)

    return len(piv) == n

def matrix_rank(m: Matrix) -> int:
    _, piv = gauss_elimination(m)
    return len(piv)
