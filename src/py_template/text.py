"""
What slugify does: it turns a title into a URL-safe string.

"Hello World" gives "hello-world"
" Spaces everywhere " gives "spaces-everywhere"
"C'est déjà l'été!" gives "cest-deja-lete"
"a--b__c" gives "a-b-c"
"" gives ""

"""

import re
import unicodedata


def slugify(text: str) -> str:
    text = text.lower().replace("'", "")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")
