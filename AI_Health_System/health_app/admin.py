from django.contrib import admin
from .models import ConsultationHistory, UserProfile

admin.site.register(UserProfile)
admin.site.register(ConsultationHistory)
