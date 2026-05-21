from django.shortcuts import render
from .utils import get_pdf_text, upload_get_response
# Create your views here.


def home(request):
    if request.method == "POST":
        file = request.FILES.get("file")
        query = request.POST.get("query")

        if file:
            text = get_pdf_text(file)
            response = upload_get_response(text, query)
            return render(request, "notes/home.html", {"response": response})
    return render(request, "notes/home.html")
