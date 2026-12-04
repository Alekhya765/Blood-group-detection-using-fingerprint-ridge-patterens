from django.shortcuts import render,redirect
from django.template import RequestContext
from django.contrib import messages
from django.http import HttpResponse
from django.core.files.storage import FileSystemStorage
import io
import base64
import matplotlib.pyplot as plt
import cv2
import numpy as np
from keras.utils.np_utils import to_categorical
from keras.layers import  MaxPooling2D
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Convolution2D
from keras.models import Sequential, load_model, Model
import pickle
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from keras.callbacks import ModelCheckpoint
import os
import pymysql
from django.shortcuts import render
from django.contrib import messages

# ===============================
# DATABASE CONNECTION
# ===============================
def dbConnection():
    return pymysql.connect(
        host="localhost",
        user="root",
        password="root",
        database="blood_db"
    )

# ===============================
# USER REGISTER
# ===============================
def UserRegister(request):
    if request.method == "GET":
        return render(request, "UserRegister.html")

def UserRegisterAction(request):
    if request.method == "POST":
        name = request.POST.get('t1')
        email = request.POST.get('t2')
        username = request.POST.get('t3')
        password = request.POST.get('t4')

        con = dbConnection()
        cur = con.cursor()

        cur.execute("SELECT * FROM users WHERE username=%s", (username,))
        result = cur.fetchone()

        if result:
            messages.error(request, "Username already exists")
            return render(request, "UserRegister.html")

        sql = "INSERT INTO users(name,email,username,password) VALUES(%s,%s,%s,%s)"
        cur.execute(sql, (name, email, username, password))
        con.commit()
        con.close()

        messages.success(request, "User Registered Successfully")
        return render(request, "UserLogin.html")

# ===============================
# USER LOGIN
# ===============================
def UserLogin(request):
    if request.method == "GET":
        return render(request, "UserLogin.html")

def UserLoginAction(request):
    if request.method == "POST":
        username = request.POST.get('t1')
        password = request.POST.get('t2')

        con = dbConnection()
        cur = con.cursor()
        cur.execute(
            "SELECT * FROM users WHERE username=%s AND password=%s",
            (username, password)
        )
        result = cur.fetchone()
        con.close()

        if result:
            request.session['user'] = username
            return render(request, "UserHome.html", {"user": username})
        else:
            messages.error(request, "Invalid Username or Password")
            return render(request, "UserLogin.html")

# ===============================
# USER LOGOUT
# ===============================
def UserLogout(request):
    request.session.flush()
    return render(request, "index.html")

global cnn_model, labels, accuracy, precision, recall, fscore

def build_filters():
    filters = []
    ksize = 31
    for theta in np.arange(0, np.pi, np.pi / 32):
        params = {'ksize':(ksize, ksize), 'sigma':1.0, 'theta':theta, 'lambd':15.0,
                  'gamma':0.02, 'psi':0, 'ktype':cv2.CV_32F}
        kern = cv2.getGaborKernel(**params)
        kern /= 1.5*kern.sum()
        filters.append((kern,params))
    return filters

def getGabor(img, filters):
    results = []
    for kern,params in filters:
        fimg = cv2.filter2D(img, cv2.CV_8UC3, kern)
        results.append(fimg)
    return np.asarray(results[31])

path = "Dataset"
labels = []
X = []
Y = []

# for root, dirs, directory in os.walk(path):
#     for j in range(len(directory)):
#         name = os.path.basename(root)
#         if name not in labels:
#             labels.append(name.strip())

labels = []
path = "Dataset"

for folder in os.listdir(path):
    folder_path = os.path.join(path, folder)
    if os.path.isdir(folder_path):
        labels.append(folder.strip())

print("Labels:", labels)

def getLabel(name):
    index = -1
    for i in range(len(labels)):
        if labels[i] == name:
            index = i
            break
    return index

filters = build_filters()

#function to calculate all metrics
def calculateMetrics(algorithm, y_test, predict):
    global accuracy, precision, recall, fscore
    accuracy = accuracy_score(y_test,predict)*100
    precision = precision_score(y_test, predict,average='macro') * 100
    recall = recall_score(y_test, predict,average='macro') * 100
    fscore = f1_score(y_test, predict,average='macro') * 100
    
X = np.load('model/X.npy')
Y = np.load('model/Y.npy')

X = X.astype('float32')
X = X/255

indices = np.arange(X.shape[0])
np.random.shuffle(indices)
X = X[indices]
Y = Y[indices]
Y = to_categorical(Y)
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2) #split dataset into train and test

cnn_model = Sequential()
cnn_model.add(Convolution2D(32, (3 , 3), input_shape = (X_train.shape[1], X_train.shape[2], X_train.shape[3]), activation = 'relu'))
cnn_model.add(MaxPooling2D(pool_size = (2, 2)))
cnn_model.add(Convolution2D(32, (3, 3), activation = 'relu'))
cnn_model.add(MaxPooling2D(pool_size = (2, 2)))
cnn_model.add(Flatten())
cnn_model.add(Dense(units = 256, activation = 'relu'))
cnn_model.add(Dense(units = y_train.shape[1], activation = 'softmax'))
cnn_model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
if os.path.exists("model/cnn_weights.hdf5") == False:
    model_check_point = ModelCheckpoint(filepath='model/cnn_weights.hdf5', verbose = 1, save_best_only = True)
    hist = cnn_model.fit(X_train, y_train, batch_size = 32, epochs = 40, validation_data=(X_test, y_test), callbacks=[model_check_point], verbose=1)
    f = open('model/cnn_history.pckl', 'wb')
    pickle.dump(hist.history, f)
    f.close()    
else:
    cnn_model.load_weights("model/cnn_weights.hdf5")

predict = cnn_model.predict(X_test)
predict = np.argmax(predict, axis=1)
y_test1 = np.argmax(y_test, axis=1)
calculateMetrics("CNN", y_test1, predict)

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from keras.utils.np_utils import to_categorical
from sklearn.model_selection import train_test_split
import numpy as np
import pickle
import matplotlib.pyplot as plt
import io, base64

# ===============================
# TRAIN MULTIPLE MODELS
# ===============================
def TrainModels(request):

    X = np.load("model/X.npy")
    Y = np.load("model/Y.npy")

    X = X.astype('float32') / 255
    X = X.reshape(X.shape[0], -1)

    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)

    results = []

    # ================= SVM =================
    svm = SVC(kernel='linear')
    svm.fit(X_train, y_train)
    pred = svm.predict(X_test)

    results.append([
        "SVM",
        accuracy_score(y_test, pred) * 100,
        precision_score(y_test, pred, average='macro') * 100,
        recall_score(y_test, pred, average='macro') * 100,
        f1_score(y_test, pred, average='macro') * 100
    ])

    # ================= Random Forest =================
    rf = RandomForestClassifier(n_estimators=100)
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)

    results.append([
        "Random Forest",
        accuracy_score(y_test, pred) * 100,
        precision_score(y_test, pred, average='macro') * 100,
        recall_score(y_test, pred, average='macro') * 100,
        f1_score(y_test, pred, average='macro') * 100
    ])

    # ================= KNN =================
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    pred = knn.predict(X_test)

    results.append([
        "KNN",
        accuracy_score(y_test, pred) * 100,
        precision_score(y_test, pred, average='macro') * 100,
        recall_score(y_test, pred, average='macro') * 100,
        f1_score(y_test, pred, average='macro') * 100
    ])

    # ================= CNN =================
    X_cnn = X.reshape(-1, 32, 32, 3)
    y_cat = to_categorical(Y)

    X_train, X_test, y_train, y_test = train_test_split(X_cnn, y_cat, test_size=0.2)

    cnn = Sequential()
    cnn.add(Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)))
    cnn.add(MaxPooling2D((2,2)))
    cnn.add(Flatten())
    cnn.add(Dense(128, activation='relu'))
    cnn.add(Dense(y_cat.shape[1], activation='softmax'))
    cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    history = cnn.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test), verbose=0)

    pred = np.argmax(cnn.predict(X_test), axis=1)
    y_true = np.argmax(y_test, axis=1)

    results.append([
        "CNN",
        accuracy_score(y_true, pred) * 100,
        precision_score(y_true, pred, average='macro') * 100,
        recall_score(y_true, pred, average='macro') * 100,
        f1_score(y_true, pred, average='macro') * 100
    ])

    # ================= GRAPH =================
    names = [r[0] for r in results]
    acc = [r[1] for r in results]

    plt.figure()
    plt.bar(names, acc)
    plt.ylabel("Accuracy (%)")
    plt.title("Model Comparison")

    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    graph = base64.b64encode(buf.getvalue()).decode()
    plt.close()

    return render(request, "TrainModels.html", {
        "results": results,
        "graph": graph
    })

# def PredictAction(request):
#     if request.method == 'POST':
#         global labels, filters

#         cnn_model = load_model("model/cnn_weights.hdf5")

#         filename = request.FILES['t1'].name
#         image = request.FILES['t1'].read()

#         if os.path.exists("BloodApp/static/" + filename):
#             os.remove("BloodApp/static/" + filename)

#         with open("BloodApp/static/" + filename, "wb") as file:
#             file.write(image)

#         # ===== PREDICTION =====
#         img = cv2.imread("BloodApp/static/" + filename)
#         img = getGabor(img, filters)
#         img = cv2.resize(img, (32, 32))
#         img = img.reshape(1, 32, 32, 3)
#         img = img.astype('float32') / 255

#         predict = cnn_model.predict(img)
#         predict = np.argmax(predict)

#         # ===== DISPLAY IMAGE =====
#         display_img = cv2.imread("BloodApp/static/" + filename)
#         display_img = cv2.resize(display_img, (500, 450))
#         display_img = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)

#         result_text = "Predicted As : " + labels[predict]
#         cv2.putText(display_img, result_text, (10, 30),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

#         plt.figure(figsize=(6, 4))
#         plt.imshow(display_img)
#         plt.axis('off')

#         buf = io.BytesIO()
#         plt.savefig(buf, format='png', bbox_inches='tight')
#         img_b64 = base64.b64encode(buf.getvalue()).decode()
#         plt.close()

#         # ===== OUTPUT FOR USERHOME =====
#         output = '<font size="4" color="blue">' + result_text + '</font>'
#         context = {'data': output, 'img': img_b64}

#         # ===== SAVE FOR OUTPUTRESULTS (SESSION) =====
#         request.session['prev_input_image'] = filename
#         request.session['prev_prediction'] = result_text
#         request.session['prev_output_image'] = img_b64

#         # ✅ RENDER USERHOME (DO NOT REDIRECT)
#         return render(request, 'UserHome.html', context)

def PredictAction(request):
    if request.method == 'POST':
        global labels, filters

        # ===== LOAD MODEL =====
        try:
            cnn_model = load_model("model/cnn_weights.hdf5")
        except:
            return HttpResponse("Error loading model")

        # ===== CHECK FILE INPUT =====
        if 't1' not in request.FILES:
            return HttpResponse("No file uploaded")

        uploaded_file = request.FILES['t1']

        if uploaded_file.name == "":
            return HttpResponse("Empty file name")

        filename = uploaded_file.name
        image = uploaded_file.read()

        filepath = "BloodApp/static/" + filename

        # ===== SAVE FILE =====
        if os.path.exists(filepath):
            os.remove(filepath)

        with open(filepath, "wb") as f:
            f.write(image)

        # ===== READ IMAGE =====
        img = cv2.imread(filepath)

        if img is None:
            return HttpResponse("Invalid image")

        try:
            img = getGabor(img, filters)
        except:
            return HttpResponse("Error in Gabor processing")

        img = cv2.resize(img, (32, 32))
        img = img.reshape(1, 32, 32, 3)
        img = img.astype('float32') / 255

        # ===== PREDICTION =====
        pred = cnn_model.predict(img)

        if len(pred) == 0:
            return HttpResponse("Prediction failed")

        predict = np.argmax(pred)

        # ===== FIX LABELS ISSUE =====
        if len(labels) == 0:
            return HttpResponse("Labels list is empty. Check dataset folder.")

        if predict >= len(labels):
            return HttpResponse(f"Prediction index {predict} out of range. Labels size: {len(labels)}")

        result_label = labels[predict]
        result_text = "Predicted As : " + result_label

        # ===== DISPLAY IMAGE =====
        display_img = cv2.imread(filepath)
        display_img = cv2.resize(display_img, (500, 450))
        display_img = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)

        cv2.putText(display_img, result_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        plt.figure(figsize=(6, 4))
        plt.imshow(display_img)
        plt.axis('off')

        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        img_b64 = base64.b64encode(buf.getvalue()).decode()
        plt.close()

        # ===== OUTPUT =====
        output = '<font size="4" color="blue">' + result_text + '</font>'

        request.session['prev_input_image'] = filename
        request.session['prev_prediction'] = result_text
        request.session['prev_output_image'] = img_b64

        return render(request, 'UserHome.html', {
            'data': output,
            'img': img_b64
        })


def Predict(request):
    if request.method == 'GET':
       return render(request, 'Predict.html', {})    
def AdminLogin(request):
    if request.method == 'GET':
        return render(request, 'AdminLogin.html', {}) 

def index(request):
    if request.method == 'GET':
        return render(request, 'index.html', {})   
def AdminLoginAction(request):
    if request.method == 'POST':
        username = request.POST.get('t1')
        password = request.POST.get('t2')

        # Hardcoded admin credentials (can be replaced with DB later)
        if username == 'admin' and password == 'admin':
            context = {'data': 'Welcome Admin'}
            return render(request, 'AdminDashboard.html', context)
        else:
            context = {'data': 'Invalid Admin Credentials'}
            return render(request, 'AdminLogin.html', context)
def AdminDashboard(request):
    return render(request, "AdminDashboard.html")
import matplotlib.pyplot as plt
import io
import base64
import numpy as np
from django.shortcuts import render

def ComparisonGraphs(request):

    # Example algorithm results (replace with DB/model results if needed)
    algorithms = ['CNN', 'SVM', 'Random Forest', 'KNN', 'Naive Bayes']
    accuracy = [92.5, 88.2, 90.8, 85.6, 83.9]

    graphs = {}

    # ================= BAR CHART =================
    plt.figure()
    plt.bar(algorithms, accuracy)
    plt.title("Accuracy Comparison - Bar Chart")
    plt.xlabel("Algorithms")
    plt.ylabel("Accuracy (%)")
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    graphs['bar'] = base64.b64encode(buf.getvalue()).decode('utf-8')

    # ================= LINE CHART =================
    plt.figure()
    plt.plot(algorithms, accuracy, marker='o')
    plt.title("Accuracy Comparison - Line Chart")
    plt.xlabel("Algorithms")
    plt.ylabel("Accuracy (%)")
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    graphs['line'] = base64.b64encode(buf.getvalue()).decode('utf-8')

    # ================= PIE CHART =================
    plt.figure()
    plt.pie(accuracy, labels=algorithms, autopct='%1.1f%%', startangle=140)
    plt.title("Accuracy Distribution - Pie Chart")
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    graphs['pie'] = base64.b64encode(buf.getvalue()).decode('utf-8')

    # ================= HISTOGRAM =================
    plt.figure()
    plt.hist(accuracy, bins=5)
    plt.title("Accuracy Distribution - Histogram")
    plt.xlabel("Accuracy (%)")
    plt.ylabel("Frequency")
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    graphs['hist'] = base64.b64encode(buf.getvalue()).decode('utf-8')

    return render(request, "ComparisonGraphs.html", {
        'bar': graphs['bar'],
        'line': graphs['line'],
        'pie': graphs['pie'],
        'hist': graphs['hist']
    })

def ManageUsers(request):
    con = dbConnection()
    cur = con.cursor()
    cur.execute("SELECT * FROM users")
    data = cur.fetchall()
    con.close()
    return render(request, "ManageUsers.html", {"users": data})

def DeleteUser(request, user_id):
    con = dbConnection()
    cur = con.cursor()
    cur.execute("DELETE FROM users WHERE id = %s", (user_id,))
    con.commit()
    con.close()
    return redirect("ManageUsers")
from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
import cv2
import numpy as np
import os
def OutputResults(request):
    return render(request, "OutputResults.html", {
        "input_image": request.session.get("prev_input_image"),
        "prediction": request.session.get("prev_prediction"),
        "output_image": request.session.get("prev_output_image")
    })



def UserHome(request):
    if 'user' not in request.session:
        return render(request, "UserLogin.html")
    return render(request, "UserHome.html")

def MyProfile(request):
    return render(request, "MyProfile.html")

def About(request):
    return render(request, "About.html")

import os
import matplotlib.pyplot as plt
import io
import base64

def DataAnalysis(request):

    # ===== DATASET PATH (CHANGE IF NEEDED) =====
    DATASET_PATH = "Dataset"

    blood_groups = []
    counts = []

    # Read folders dynamically
    for folder in sorted(os.listdir(DATASET_PATH)):
        folder_path = os.path.join(DATASET_PATH, folder)

        if os.path.isdir(folder_path):
            blood_groups.append(folder)
            counts.append(len(os.listdir(folder_path)))

    # ===== BAR CHART =====
    plt.figure(figsize=(9, 5))
    plt.bar(blood_groups, counts)
    plt.title("Blood Group Image Distribution (Dataset Analysis)")
    plt.xlabel("Blood Group")
    plt.ylabel("Number of Images")

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    img = base64.b64encode(buf.getvalue()).decode()
    plt.close()

    return render(request, "DataAnalysis.html", {"img": img})

def Logout(request):
    request.session.flush()   # clears user/admin session
    return render(request, 'index.html')
