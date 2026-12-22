from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('signup/', views.signup_view, name='signup'),
    path('login/', views.login_view, name='login'),
    path('profile/', views.profile_view, name='profile'),
    path(
        'profile/history/<int:history_id>/delete/',
        views.delete_history_view,
        name='delete_history',
    ),
    path('predict/', views.predict_view, name='predict'),
    path('api/analyze/', views.analyze_api_view, name='analyze_api'),
    path('logout/', views.logout_view, name='logout'),
]
