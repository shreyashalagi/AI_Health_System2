import json

from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse

from .models import ConsultationHistory, UserProfile


class HealthAppTests(TestCase):
    """Tests for multi-source analysis, profile editing, and consultation history."""

    def test_home_and_predict_pages_render(self):
        home_resp = self.client.get(reverse('home'))
        self.assertEqual(home_resp.status_code, 200)
        self.assertContains(home_resp, 'AI Health Prediction System')

        predict_resp = self.client.get(reverse('predict'))
        self.assertEqual(predict_resp.status_code, 200)
        self.assertContains(predict_resp, 'ChatGPT')
        self.assertContains(predict_resp, 'Perplexity')
        self.assertContains(predict_resp, 'Google Search')
        self.assertContains(predict_resp, 'Claude')

    def test_analyze_api_single_sources_and_compare_all(self):
        for source in ('ml_model', 'chatgpt', 'perplexity', 'google_search', 'claude'):
            resp = self.client.post(
                reverse('analyze_api'),
                data=json.dumps({'symptoms': 'fever and cough', 'source': source}),
                content_type='application/json',
            )
            self.assertEqual(resp.status_code, 200)
            payload = resp.json()
            self.assertEqual(payload['mode'], 'single')
            self.assertIn(source, payload['results'])
            self.assertTrue(payload['results'][source]['condition'])

        compare_resp = self.client.post(
            reverse('analyze_api'),
            data=json.dumps({'symptoms': 'high bp and fatigue', 'source': 'all'}),
            content_type='application/json',
        )
        self.assertEqual(compare_resp.status_code, 200)
        compare_payload = compare_resp.json()
        self.assertEqual(compare_payload['mode'], 'all')
        self.assertEqual(
            set(compare_payload['results'].keys()),
            {'ml_model', 'chatgpt', 'perplexity', 'google_search', 'claude'},
        )

    def test_analyze_api_validation_errors(self):
        empty_resp = self.client.post(
            reverse('analyze_api'),
            data=json.dumps({'symptoms': '', 'source': 'chatgpt'}),
            content_type='application/json',
        )
        self.assertEqual(empty_resp.status_code, 400)

        bad_source_resp = self.client.post(
            reverse('analyze_api'),
            data=json.dumps({'symptoms': 'fever', 'source': 'unknown'}),
            content_type='application/json',
        )
        self.assertEqual(bad_source_resp.status_code, 400)

    def test_dashboard_profile_edit_and_history_lifecycle(self):
        signup_resp = self.client.post(reverse('signup'), {
            'username': 'patient_compare',
            'email': 'compare@example.com',
            'password1': 'StrongPass123!',
            'password2': 'StrongPass123!',
        })
        self.assertRedirects(signup_resp, reverse('profile'))

        user = User.objects.get(username='patient_compare')
        self.assertTrue(UserProfile.objects.filter(user=user).exists())

        # Edit profile
        edit_resp = self.client.post(reverse('profile'), {
            'action': 'update_profile',
            'email': 'updated@example.com',
            'age': 28,
            'gender': 'Female',
            'blood_group': 'O+',
            'phone': '9876543210',
            'address': 'Bengaluru',
            'allergies': 'Pollen',
        })
        self.assertRedirects(edit_resp, reverse('profile'))
        profile = UserProfile.objects.get(user=user)
        self.assertEqual(profile.age, 28)
        self.assertEqual(profile.blood_group, 'O+')

        # Analyze via API -> saves ConsultationHistory
        api_resp = self.client.post(
            reverse('analyze_api'),
            data=json.dumps({'symptoms': 'fever', 'source': 'perplexity'}),
            content_type='application/json',
        )
        self.assertEqual(api_resp.status_code, 200)
        history_id = api_resp.json()['saved_history_id']
        self.assertIsNotNone(history_id)
        self.assertEqual(ConsultationHistory.objects.filter(user=user).count(), 1)

        # Dashboard displays history
        dash_resp = self.client.get(reverse('profile'))
        self.assertEqual(dash_resp.status_code, 200)
        self.assertContains(dash_resp, 'Perplexity (Sonar)')
        self.assertContains(dash_resp, 'Bengaluru')

        # Delete history entry
        del_resp = self.client.post(reverse('delete_history', args=[history_id]))
        self.assertRedirects(del_resp, reverse('profile'))
        self.assertEqual(ConsultationHistory.objects.filter(user=user).count(), 0)
