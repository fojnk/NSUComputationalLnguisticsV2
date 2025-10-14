from django.contrib import admin

from django.db import models
from .models import Test
from .models import Corpus, Text

from .models import Corpus, Text

admin.site.register(Corpus)
admin.site.register(Text)


class TestAdmin(admin.ModelAdmin):
    model = Test

admin.site.register(Test, TestAdmin)