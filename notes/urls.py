from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path("register/", views.register, name="register"),
    path("login_view/", views.login_view, name="login"),
    path("logout_view/", views.logout_view, name="logout"),
    path("dashboard/", views.dashboard, name="dashboard"),   
    path("select_document/<int:document_id>/", views.select_document, name="select_document")
]