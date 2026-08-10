from linalg import Vector, Matrix, determinant, minor_matrix, cofactor, adjoint, inverse

# --- Vector basics ---
a = Vector([1, 2, 3])
b = Vector([4, 5, 6])

print("a + b:", a + b)          # expect Vector([5, 7, 9])
print("a - b:", a - b)          # expect Vector([-3, -3, -3])
print("a . b:", a.dot(b))       # expect 32
print("|a|:", a.magnitude)      # expect sqrt(14) ~= 3.7417
print("a normalized:", a.get_normalized())
print("cos(a, b):", a.cosine_similarity(b))  # expect ~0.9746

# --- Matrix @ Vector (square, so output dim == input dim) ---
W = Matrix([[1, 2], [3, 4]])
x = Vector([5, 6])
print("W @ x:", W @ x)          # expect [17, 39]

# --- Matrix @ Vector (non-square: 4 rows, 3 cols -> should give a 4-dim result) ---
W2 = Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
x2 = Vector([2, 3, 4])
print("W2 @ x2:", W2 @ x2)      # expect [2, 3, 4, 9]

# --- Matrix @ Matrix ---
M1 = Matrix([[1, 2], [3, 4]])
M2 = Matrix([[5, 6], [7, 8]])
print("M1 @ M2:", (M1 @ M2).rows)  # expect [[19, 22], [43, 50]]


# --- Matrix elementwise/scalar mul, add, sub, identity ---
E1 = Matrix([[1, 2], [3, 4]])
E2 = Matrix([[5, 6], [7, 8]])
print("\nE1 * E2 (elementwise):", (E1 * E2).rows)   # expect [[5,12],[21,32]]
print("E1 * 3 (scalar):", (E1 * 3).rows)             # expect [[3,6],[9,12]]
print("E1 + E2:", (E1 + E2).rows)                    # expect [[6,8],[10,12]]
print("E1 - E2:", (E1 - E2).rows)                    # expect [[-4,-4],[-4,-4]]
print("identity(3):", Matrix.identity(3).rows)       # expect [[1,0,0],[0,1,0],[0,0,1]]

# --- minor_matrix: delete a row and column ---
M3 = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print("\nminor_matrix(M3, 1, 1):", minor_matrix(M3, 1, 1).rows)  # expect [[1,3],[7,9]]
print("minor_matrix(M3, 0, 2):", minor_matrix(M3, 0, 2).rows)    # expect [[4,5],[7,8]]

# --- cofactor: signed minors, checkerboard pattern ---
# for [[a,b],[c,d]], cofactor should be [[d,-c],[-b,a]]
C = Matrix([[1, 2], [3, 4]])
print("\ncofactor([[1,2],[3,4]]):", cofactor(C).rows)  # expect [[4,-3],[-2,1]]

# --- adjoint: transpose of cofactor matrix ---
print("adjoint([[1,2],[3,4]]):", adjoint(C).rows)      # expect [[4,-2],[-3,1]]

# --- inverse: the real end-to-end test. A @ A.inverse() must equal identity ---
A = Matrix([[4, 7], [2, 6]])
Ainv = inverse(A)
print("\ninverse([[4,7],[2,6]]):", Ainv.rows)           # expect [[0.6,-0.7],[-0.2,0.4]]
print("A @ A.inverse():", (A @ Ainv).rows)              # expect [[1.0,0.0],[0.0,1.0]]

A3 = Matrix([[2, 0, 1], [1, 3, 2], [1, 0, 2]])
A3inv = inverse(A3)
print("\ninverse(3x3):", A3inv.rows)
print("A3 @ A3.inverse():", (A3 @ A3inv).rows)          # expect identity(3), floats


# --- QR reconstruction: Q @ R should always rebuild the original vectors ---
from linalg import gram_schmid


def check_qr(vectors, label):
    Q, R = gram_schmid(vectors)
    original = Matrix([v.components[:] for v in vectors]).transpose()  # vectors as columns
    reconstructed = Q @ Matrix(R)
    print(f"\n{label}")
    print("original     :", original.rows)
    print("Q @ R        :", reconstructed.rows)
    print("MATCH:", original.rows == reconstructed.rows)


# --- Determinant: sign must alternate on cofactor expansion, not just magnitude ---
swap = Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
print("\ndet(row-swap permutation matrix):", determinant(swap))  # expect -1, not 1
print("det(identity 3x3):", determinant(Matrix.identity(3)))     # expect 1


# baseline: already worked before, should still pass
check_qr(
    [Vector([1, 0, 0]), Vector([0, 1, 0]), Vector([2, 1, 0])],
    "baseline (dependent vector is LAST)",
)

# dependent vector in the MIDDLE - breaks the len(parsed_vectors) vs i assumption
check_qr(
    [Vector([1, 0, 0]), Vector([2, 0, 0]), Vector([0, 1, 0])],
    "dependent vector in the MIDDLE",
)

# magnitudes that aren't 1 - breaks the hardcoded diagonal = 1 assumption
check_qr(
    [Vector([2, 0, 0]), Vector([4, 0, 0]), Vector([0, 3, 0])],
    "non-unit magnitudes + dependent in middle",
)


# --- eigenvalue_2x2: sum of eigenvalues must equal trace, product must equal det ---
from linalg import eigenvalue_2x2


def check_eigenvalues(matrix, label):
    l1, l2 = eigenvalue_2x2(matrix)
    print(f"\n{label}")
    print("eigenvalues:", (l1, l2))
    print("sum vs trace:", l1 + l2, "vs", matrix.trace())
    print("product vs det:", l1 * l2, "vs", determinant(matrix))


check_eigenvalues(Matrix([[2, 0], [0, 0.5]]), "diagonal matrix [[2,0],[0,0.5]]")  # expect (2.0, 0.5)
check_eigenvalues(Matrix([[4, 1], [2, 3]]), "[[4,1],[2,3]]")                      # expect (5.0, 2.0)
check_eigenvalues(Matrix([[2, 1], [1, 2]]), "symmetric [[2,1],[1,2]]")            # expect (3.0, 1.0)


# --- eigenvector_2x2: the real test is A @ v == lambda * v, not clean numbers ---
from linalg import eigenvector_2x2


def check_eigenvectors(matrix, label):
    l1, l2 = eigenvalue_2x2(matrix)
    v1, v2 = eigenvector_2x2(matrix)
    print(f"\n{label}")
    print(f"  v1={v1.rows}  A@v1={(matrix @ v1).rows}  l1*v1={(v1 * l1).rows}")  # last two must match
    print(f"  v2={v2.rows}  A@v2={(matrix @ v2).rows}  l2*v2={(v2 * l2).rows}")  # last two must match


check_eigenvectors(Matrix([[4, 1], [2, 3]]), "[[4,1],[2,3]]")           # hand-verified: v1~(1,1), v2~(1,-2)
check_eigenvectors(Matrix([[2, 1], [1, 2]]), "symmetric [[2,1],[1,2]]")
check_eigenvectors(Matrix([[2, 0], [0, 0.5]]), "diagonal [[2,0],[0,0.5]]")  # watch this one closely
