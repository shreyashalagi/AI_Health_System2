import json
from collections import Counter

from django import forms
from django.contrib import messages
from django.contrib.auth import login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.contrib.auth.models import User
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_POST

from .models import ConsultationHistory, UserProfile
from .services import SOURCE_METADATA, analyze_symptoms


class SignUpForm(UserCreationForm):
    """Registration form capturing username, email, and confirmed password."""

    email = forms.EmailField(required=True)

    class Meta(UserCreationForm.Meta):
        model = User
        fields = ('username', 'email')


class UserProfileForm(forms.ModelForm):
    """Editable patient demographics and medical notes for the dashboard."""

    email = forms.EmailField(required=False)

    class Meta:
        model = UserProfile
        fields = ('age', 'gender', 'blood_group', 'phone', 'address', 'allergies')
        widgets = {
            'age': forms.NumberInput(attrs={'class': 'form-control', 'min': 0, 'max': 130}),
            'gender': forms.Select(
                choices=[
                    ('', 'Select gender'),
                    ('Male', 'Male'),
                    ('Female', 'Female'),
                    ('Other', 'Other'),
                ],
                attrs={'class': 'form-select'},
            ),
            'blood_group': forms.Select(
                choices=[
                    ('', 'Select blood group'),
                    ('A+', 'A+'), ('A-', 'A-'),
                    ('B+', 'B+'), ('B-', 'B-'),
                    ('AB+', 'AB+'), ('AB-', 'AB-'),
                    ('O+', 'O+'), ('O-', 'O-'),
                ],
                attrs={'class': 'form-select'},
            ),
            'phone': forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'Phone number'}),
            'address': forms.Textarea(attrs={'class': 'form-control', 'rows': 2, 'placeholder': 'City / Address'}),
            'allergies': forms.Textarea(attrs={'class': 'form-control', 'rows': 2, 'placeholder': 'Known allergies or chronic conditions'}),
        }


def _record_consultation(user, symptoms_text: str, source: str, analysis: dict):
    """Save an analysis snapshot to ConsultationHistory for authenticated users."""
    if not user or not user.is_authenticated:
        return None

    results = analysis.get('results', {})
    if source == 'all':
        source_label = 'Compare All'
        first_res = results.get('ml_model') or next(iter(results.values()), {})
        condition = first_res.get('condition', 'Multi-Source Comparison')
        summary = ' | '.join(
            f'{item.get("label")}: {item.get("condition")}'
            for item in results.values()
        )
    else:
        item = results.get(source, {})
        source_label = item.get('label', SOURCE_METADATA.get(source, source))
        condition = item.get('condition', '')
        summary = item.get('summary', '')

    return ConsultationHistory.objects.create(
        user=user,
        symptoms=symptoms_text,
        source=source_label,
        predicted_condition=condition[:150],
        response_summary=summary,
        raw_results=results,
    )


def home(request):
    """Serves the home page (index.html)."""
    return render(request, 'index.html')


def signup_view(request):
    """Handles new user registration and creates an associated UserProfile."""
    if request.method == 'POST':
        form = SignUpForm(request.POST)
        if form.is_valid():
            user = form.save()
            UserProfile.objects.get_or_create(user=user)
            login(request, user)
            return redirect('profile')
    else:
        form = SignUpForm()

    return render(request, 'signup.html', {'form': form})


def login_view(request):
    """Handles user login using Django's built-in AuthenticationForm."""
    if request.method == 'POST':
        form = AuthenticationForm(data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            return redirect('profile')
        messages.error(request, 'Invalid username or password.')
    else:
        form = AuthenticationForm()

    return render(request, 'login.html', {'form': form})


@login_required(login_url='login')
def profile_view(request):
    """Patient dashboard showing editable profile, quick analyzer, and consultation history."""
    profile, _ = UserProfile.objects.get_or_create(user=request.user)

    if request.method == 'POST':
        action = request.POST.get('action', 'update_profile')
        if action == 'update_profile':
            profile_form = UserProfileForm(request.POST, instance=profile)
            if profile_form.is_valid():
                profile_form.save()
                new_email = profile_form.cleaned_data.get('email', '').strip()
                if new_email and new_email != request.user.email:
                    request.user.email = new_email
                    request.user.save(update_fields=['email'])
                messages.success(request, 'Profile details updated successfully.')
                return redirect('profile')
        else:
            profile_form = UserProfileForm(instance=profile, initial={'email': request.user.email})
    else:
        profile_form = UserProfileForm(instance=profile, initial={'email': request.user.email})

    source_filter = request.GET.get('source', '').strip()
    all_history = ConsultationHistory.objects.filter(user=request.user)
    filtered_history = all_history.filter(source=source_filter) if source_filter else all_history

    source_counts = Counter(all_history.values_list('source', flat=True))
    top_source = source_counts.most_common(1)[0][0] if source_counts else 'None yet'
    latest_entry = all_history.first()

    return render(request, 'profile.html', {
        'profile': profile,
        'profile_form': profile_form,
        'history_list': filtered_history[:25],
        'total_checks': all_history.count(),
        'top_source': top_source,
        'latest_entry': latest_entry,
        'source_filter': source_filter,
        'available_sources': list(dict.fromkeys(all_history.values_list('source', flat=True))),
    })


@login_required(login_url='login')
@require_POST
def delete_history_view(request, history_id):
    """Deletes a single consultation history entry owned by the logged-in user."""
    entry = get_object_or_404(ConsultationHistory, id=history_id, user=request.user)
    entry.delete()
    messages.success(request, 'History entry removed.')
    return redirect('profile')


def predict_view(request):
    """Multi-source symptom predictor & side-by-side comparison workspace."""
    symptom = request.GET.get('symptoms', '').strip()
    initial_results = None

    if request.method == 'POST':
        symptom = request.POST.get('symptom', '').strip()
        source = request.POST.get('source', 'ml_model').strip() or 'ml_model'
        if symptom:
            try:
                analysis = analyze_symptoms(symptom, source)
                initial_results = analysis['results']
                _record_consultation(request.user, symptom, source, analysis)
            except ValueError as exc:
                messages.error(request, str(exc))

    return render(request, 'predict.html', {
        'symptom': symptom,
        'initial_results_json': json.dumps(initial_results) if initial_results else 'null',
    })


@require_POST
def analyze_api_view(request):
    """JSON endpoint for same-page single-source or multi-source symptom analysis."""
    try:
        payload = json.loads(request.body.decode('utf-8')) if request.body else request.POST
    except ValueError:
        return JsonResponse({'error': 'Invalid JSON payload.'}, status=400)

    symptoms = str(payload.get('symptoms', '')).strip()
    source = str(payload.get('source', 'ml_model')).strip()

    if not symptoms:
        return JsonResponse({'error': 'Please enter your symptoms first.'}, status=400)

    try:
        analysis = analyze_symptoms(symptoms, source)
    except ValueError as exc:
        return JsonResponse({'error': str(exc)}, status=400)

    saved = _record_consultation(request.user, symptoms, source, analysis)
    return JsonResponse({
        'symptoms': symptoms,
        'mode': analysis['mode'],
        'results': analysis['results'],
        'saved_history_id': saved.id if saved else None,
        'saved_at': timezone.localtime(saved.created_at).strftime('%Y-%m-%d %H:%M') if saved else None,
    })


def logout_view(request):
    """Logs out the user and redirects them to the homepage."""
    logout(request)
    return redirect('home')
