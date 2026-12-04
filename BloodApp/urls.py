from django.urls import path
from . import views

urlpatterns = [

    path('', views.index),
    path('index.html', views.index),

    # ADMIN
    path('AdminLogin', views.AdminLogin, name='AdminLogin'),
    path('AdminLoginAction', views.AdminLoginAction, name='AdminLoginAction'),

    path('AdminDashboard', views.AdminDashboard),
    path('TrainModels', views.TrainModels),
    path('ComparisonGraphs', views.ComparisonGraphs),
    path('ManageUsers', views.ManageUsers, name='ManageUsers'),
    path('DeleteUser/<int:user_id>/', views.DeleteUser, name='DeleteUser'),
    path('OutputResults', views.OutputResults),

    # USER
    path('UserRegister', views.UserRegister),
    path('UserRegisterAction', views.UserRegisterAction),
    path('UserLogin', views.UserLogin),
    path('UserLoginAction', views.UserLoginAction),
    path('UserHome', views.UserHome),
    path('MyProfile', views.MyProfile),
    path('About', views.About),
    path('DataAnalysis', views.DataAnalysis),
    path('Predict', views.Predict, name='Predict'),
    path('PredictAction', views.PredictAction, name='PredictAction'),

    path('Logout', views.Logout),
]
