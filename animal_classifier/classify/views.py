import uuid
import os
from django.conf import settings
from django.shortcuts import render
from .forms import ImageUploadForm
from .ml.model_loader import ImageNetAnimalClassifier

classifier = ImageNetAnimalClassifier(model_type="L")


def upload_view(request):
    form = ImageUploadForm()
    results = None
    image_url = None

    if request.method == "POST":
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            image = form.cleaned_data["image"]

            filename = f"{uuid.uuid4()}_{image.name}"
            save_path = os.path.join(settings.MEDIA_ROOT, filename)
            os.makedirs(settings.MEDIA_ROOT, exist_ok=True)

            with open(save_path, "wb+") as f:
                for chunk in image.chunks():
                    f.write(chunk)

            image_url = settings.MEDIA_URL + filename

            try:
                results = classifier.predict(save_path, topk=5)
            except Exception as e:
                results = [("Image processing error", 0)]

    return render(request, "classify/upload.html", {
        "form": form,
        "results": results,
        "image_url": image_url,
    })
