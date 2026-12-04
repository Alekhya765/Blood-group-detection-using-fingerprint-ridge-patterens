import matplotlib.pyplot as plt

# Dataset
algorithms = ['CNN', 'SVM', 'Random Forest', 'KNN', 'Naive Bayes']
accuracy = [92, 88, 91, 85, 84]

# -------------------- Bar Chart --------------------
plt.figure()
plt.bar(algorithms, accuracy)
plt.xlabel('Algorithms')
plt.ylabel('Accuracy (%)')
plt.title('Accuracy Comparison - Bar Chart')
plt.show()

# -------------------- Line Chart --------------------
plt.figure()
plt.plot(algorithms, accuracy, marker='o')
plt.xlabel('Algorithms')
plt.ylabel('Accuracy (%)')
plt.title('Accuracy Comparison - Line Chart')
plt.show()

# -------------------- Pie Chart --------------------
plt.figure()
plt.pie(accuracy, labels=algorithms, autopct='%1.1f%%', startangle=90)
plt.title('Accuracy Distribution - Pie Chart')
plt.show()

# -------------------- Histogram --------------------
plt.figure()
plt.hist(accuracy, bins=5)
plt.xlabel('Accuracy (%)')
plt.ylabel('Frequency')
plt.title('Accuracy Distribution - Histogram')
plt.show()
