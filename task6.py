# Import required libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix

# Step 1: Load the Iris dataset
iris = load_iris()

# Step 2: Separate features and labels
X = iris.data
y = iris.target

# Step 3: Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=1
)

# Step 4: Train the unscaled k-NN model
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# Step 5: Evaluate the unscaled model
old_accuracy = knn.score(X_test, y_test)
print(f"Unscaled test accuracy: {old_accuracy * 100:.2f}%")

# Step 6: Create MinMaxScaler and scale the features
scaler = MinMaxScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 7: Train a new k-NN model using scaled data
knn_scaled = KNeighborsClassifier(n_neighbors=3)
knn_scaled.fit(X_train_scaled, y_train)

# Step 8: Predict using the scaled model
y_pred_scaled = knn_scaled.predict(X_test_scaled)

# Step 9: Evaluate the scaled model
new_accuracy = knn_scaled.score(X_test_scaled, y_test)
print(f"Scaled test accuracy: {new_accuracy * 100:.2f}%")

# Step 10: Display classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred_scaled,
        target_names=iris.target_names
    )
)

# Step 11: Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_scaled))
