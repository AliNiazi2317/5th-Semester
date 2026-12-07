
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

# Creating the dataset
df = pd.DataFrame({
    "speed": [2, 3, 4, 5, 6, 7, 8],
    "strength": [3, 4, 5, 6, 5, 5, 5],
    "level": ["Beginner", "Beginner", "Beginner", "Beginner",
              "Advanced", "Advanced", "Beginner"]
})

# Selecting features and target
X = df[["speed", "strength"]]
y = df["level"]

# New player data
new_player = pd.DataFrame({
    "speed": [9],
    "strength": [5]
})

# KNN model with K = 1
model1 = KNeighborsClassifier(n_neighbors=1)
model1.fit(X, y)

prediction1 = model1.predict(new_player)
print("K = 1:", prediction1[0])

# KNN model with K = 3
model3 = KNeighborsClassifier(n_neighbors=3)
model3.fit(X, y)

prediction3 = model3.predict(new_player)
print("K = 3:", prediction3[0])

# Different values of K may produce different results
# because the number of neighbors voting changes.



# KNN model with K = 5
model5 = KNeighborsClassifier(n_neighbors=5)
model5.fit(X, y)

prediction5 = model5.predict(new_player)
print("K = 5:", prediction5[0])
