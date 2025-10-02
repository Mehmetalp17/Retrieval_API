# config.py
import re

# --- Terim ve Bölüm Başlığı Tanımlama Yapılandırması ---

# Terim olarak kabul edilmemesi gereken bölüm başlıkları için (büyük/küçük harf duyarsız) desenler.
SECTION_EXCLUDE_TERMS = {
    "İÇİNDEKİLER", "KAYNAKÇA", "KAYNAKLAR", "KISALTMALAR", "EKLER",
    "DİZİN", "INDEX", "GİRİŞ", "ÖNSÖZ", "TEŞEKKÜR",
}

# --- Üstbilgi/Altbilgi Kaldırma Yapılandırması ---

# Sayfa üstbilgilerini ve altbilgilerini tanımlayıp kaldırmak için regex desenleri.
PAGE_PATTERNS = {
    re.compile(r"^\s*Sermaye\s+Piyasası\s+Sözlüğü\s*$", re.IGNORECASE),
    re.compile(r"^\s*\d+\s*$"),  # Sayfa numaraları
    re.compile(r"^\s*[A-ZÇĞİÖŞÜ]\s*$"),  # Tek harfli başlıklar/altlıklar
}

# Terim olarak değerlendirilmemesi gereken URL'leri tespit etmek için regex.
URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)

# --- Ana Ayrıştırıcı Yapılandırması ---

# Bir satırın terim başlığı olarak kabul edilmesi için maksimum kelime sayısı.
MAX_WORDS_IN_TERM = 8
# Bir satırın terim başlığı olarak kabul edilmesi için minimum karakter sayısı.
MIN_TERM_LENGTH = 4
# Bir metin bloğunun geçerli bir tanım olarak kabul edilmesi için minimum karakter sayısı.
MIN_DEFINITION_LENGTH = 25