from django.shortcuts import render, redirect
from .utils import get_pdf_text, create_chunks, create_embeddings, get_context, upload_get_response, retrieve_context, summarize_chat
from .models import Chunk, Document, Chat
import faiss
from django.contrib.auth import (authenticate, login, logout)
from django.contrib.auth.models import User
# Create your views here.


def register(request):
    if request.method == "POST":
        username = request.POST.get("username")
        email = request.POST.get("email")
        password1 = request.POST.get("password1")
        password2 = request.POST.get("password2")

        if password1 != password2:
            return render(request, "notes/register.html", {
                "error": "Passwords do not match"
            })

        User.objects.create_user(username=username ,email = email, password = password1)

        return redirect("home")
    return render(request, "notes/register.html")

def login_view(request):
    if request.method == "POST":
        username = request.POST.get("username")
        password = request.POST.get("password")

        user = authenticate(
            request,
            username = username,
            password = password
        )
        if user is not None:
            login(request, user)

            return redirect("home")
        

    return render(request, "notes/login.html")


def logout_view(request):
    logout(request)
    return redirect("login")

def home(request):
    if not request.user.is_authenticated:
        return redirect("login")

    response = None
    chat_history = []

    document_id = request.session.get("document_id")

    if document_id:
        document = Document.objects.get(id = document_id, user = request.user)

        chat_history = Chat.objects.filter(document = document, user = request.user).order_by("created_at")

    if request.method == "POST":
        file = request.FILES.get("file")
        query = request.POST.get("query")

        if file:
            document = Document.objects.create(user = request.user, name = file.name, uploaded_file=file)
            request.session["document_id"] = document.id

            text = get_pdf_text(file)
            
            chunks = create_chunks(text)

            print(chunks)

            for i, chunk_data in enumerate(chunks):
                Chunk.objects.create(document = document, heading = chunk_data["heading"], chunk_id = i + 1, chunk_text = chunk_data["chunk_text"])

            create_embeddings(chunks=chunks, document=document)
        
        elif query:

            document_id = request.session.get("document_id")

            document = Document.objects.get(id = document_id, user = request.user)
            
            retrieved_chunks = retrieve_context(query = query, document = document)

            context = get_context(retrieved_chunks = retrieved_chunks)

            conversation_memory = document.conversation_memory
            response = upload_get_response(context, query=query, prev_response_summary = conversation_memory)

            Chat.objects.create(document = document, user = request.user, question = query, response = response)

            chat_history = Chat.objects.filter(document = document, user = request.user).order_by("created_at")
            

            conversation_text = ""
            for chat in chat_history:
                conversation_text += f"""
                User: {chat.question}
                response : {chat.response}
                """

            summarize_prev_response = summarize_chat(conversation_text)
            print("SUMMARIZED: ", summarize_prev_response)

            document.conversation_memory = summarize_prev_response

            document.save()

    return render(request, "notes/home.html",{
        "response": response,
        "chat_history" : chat_history,
    })


def dashboard(request):
    document = Document.objects.filter(user = request.user)

    return render(request, "notes/dashboard.html", {
        "document": document
    })

def select_document(request, document_id):
    document = Document.objects.get(
        id = document_id,
        user= request.user
    )
    request.session["document_id"] = document.id
    return redirect("home")