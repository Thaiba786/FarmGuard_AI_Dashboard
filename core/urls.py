from django.urls import path
from . import views

app_name = 'core'   # ✅ add this line

urlpatterns = [
    path('', views.dashboard, name='dashboard'),

    # API endpoints
    path('api/detect_image/', views.detect_image, name='detect_image'),
    path('api/detect_audio/', views.detect_audio, name='detect_audio'),
    path('api/logs/', views.logs, name='logs'),
    path('upload_video/', views.upload_video, name='upload_video'),

    # Web pages
    path('detect-audio/', views.audio_upload_page, name='audio_upload'),
]
