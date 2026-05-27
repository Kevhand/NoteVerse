from django.db import models
from django.contrib.auth.models import User
# Create your models here.

class Document(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    name = models.CharField(max_length = 255)
    uploaded_file = models.FileField(upload_to="./documents")
    uploaded_at = models.DateTimeField(auto_now_add=True)
    conversation_memory = models.TextField(blank = True, default = "")

class Chunk(models.Model):
    document = models.ForeignKey(Document, on_delete=models.CASCADE, null=True, blank=True)

    chunk_id = models.IntegerField()

    heading = models.CharField(max_length = 100, default="Unknown")

    chunk_text = models.TextField()

class Chat(models.Model):
    document = models.ForeignKey(Document, on_delete=models.CASCADE)
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    question = models.TextField()
    response = models.TextField()
    created_at = models.DateTimeField(auto_now_add = True)