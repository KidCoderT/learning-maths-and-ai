import numpy as np
from aiscratch.mymath.linalg import *


# 01 Implement Vector.angle_between(other) that returns the angle in degrees between two vectors
def angle_between(base: Vector, other: Vector):
    rad = math.acos(base.dot(other) / (base.magnitude * other.magnitude))
    return rad * 180 / math.pi


# 02 Create a 2D scaling matrix that doubles the x-coordinate and triples the y-coordinate, then apply it to the vector [1, 1]

print("E2")
m = Matrix([[2, 0], [0, 3]])
print(m @ Vector([1, 1]))
print()

# 03 Given 5 random word-like vectors (dimension 50), find the two most similar using cosine similarity

print("E3")
words = [Vector.rand(50) for _ in range(5)]

most_sim = (words[0], words[1])
highest_sim = -180
for i, vec1 in enumerate(words):
    for vec2 in words[i + 1 :]:
        sim = vec1.cosine_similarity(vec2)
        if sim > highest_sim:
            most_sim = (vec1, vec2)
            highest_sim = sim

print(highest_sim)
print()

# 04 Verify that the Gram-Schmidt output is truly orthonormal: check that every pair has dot product 0 and every vector has magnitude 1

print("E4")

ortho_mat, _ = gram_schmid(words)

vecs = ortho_mat.col_vectors()

for i, col1 in enumerate(vecs):
    for j, col2 in enumerate(vecs[i:]):
        dotprod = col1.dot(col2)
        if j == 0:
            assert math.isclose(dotprod, 1, abs_tol=1e-9), "The same vectors should be 1 and mag 1"
        else:
            assert math.isclose(dotprod, 0, abs_tol=1e-9), "Other vectors should give 0"

        assert math.isclose(col2.magnitude, 1, abs_tol=1e-9), "Vector magnitude must be 1"

print("All pairs dotprod is 0!")
print()


# 05 Create a 3x3 matrix with rank 2. Verify using the rank() method. Then explain what geometric object the columns span.

print("E5")
my_m = Matrix([[1, 0, 0],
[0, 1, 0],
[0, 0, 0]
              ])

m = np.array(my_m.rows)

assert np.linalg.matrix_rank(m) == 2
assert matrix_rank(my_m) == 2
print("YES")
print()
# the column spans a plane more specificaly x,y plane

# 06 Project the vector [1, 2, 3] onto [1, 1, 1]. What does the result represent geometrically?

print("E6")
v1 = Vector([1, 2, 3])
v2= Vector([1, 1, 1])

print(v1.project(v2))
# if i cast a shadow of v1 on v2. the vecotr of that shadow is what the projection gives
print()


