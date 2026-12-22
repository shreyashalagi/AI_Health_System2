from django.contrib.auth.models import User
from django.db import models


class UserProfile(models.Model):
    """Extended patient profile attached one-to-one to a Django User."""

    user = models.OneToOneField(User, on_delete=models.CASCADE)
    age = models.IntegerField(null=True, blank=True)
    gender = models.CharField(max_length=20, blank=True, default='')
    blood_group = models.CharField(max_length=10, blank=True, default='')
    phone = models.CharField(max_length=15, blank=True, default='')
    address = models.TextField(blank=True, default='')
    allergies = models.TextField(blank=True, default='')
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return self.user.username


class ConsultationHistory(models.Model):
    """Stores symptom predictions and source comparison snapshots for a user."""

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='consultations')
    symptoms = models.TextField()
    source = models.CharField(max_length=50)
    predicted_condition = models.CharField(max_length=150, blank=True, default='')
    response_summary = models.TextField()
    raw_results = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f'{self.user.username} - {self.source} ({self.created_at:%Y-%m-%d %H:%M})'
