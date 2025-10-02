# pdf_parser.py

import os
import json
import re
import argparse
import logging
from enum import Enum, auto
from typing import List, Dict, Optional

import pdfplumber
import unicodedata

# Ayarları yapılandırma dosyasından içe aktar
from config import (
    SECTION_EXCLUDE_TERMS,
    PAGE_PATTERNS,
    URL_RE,
    MAX_WORDS_IN_TERM,
    MIN_TERM_LENGTH,
    MIN_DEFINITION_LENGTH,
)

# --- Logging Kurulumu ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Ayrıştırma Mantığı için Durum Makinesi ---
class ParserState(Enum):
    SEARCHING_FOR_TERM = auto()
    READING_DEFINITION = auto()

# --- Yardımcı Fonksiyonlar ---

def clean_text(text: str) -> str:
    """Metin üzerinde temel normalleştirme ve temizlik işlemleri yapar."""
    if not text:
        return ""
    # NFKC normalizasyonu, karakterleri birleştirir ve uyumluluğu artırır.
    text = unicodedata.normalize("NFKC", text)
    # Yaygın hatalı karakterleri düzelt
    text = text.replace("İ!", "İ").replace("!", "i").replace("‘", "'").replace("’", "'")
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def is_page_header_or_footer(line: str) -> bool:
    """Bir satırın yaygın üstbilgi veya altbilgi desenleriyle eşleşip eşleşmediğini kontrol eder."""
    stripped_line = line.strip()
    if not stripped_line:
        return False
    for pattern in PAGE_PATTERNS:
        if pattern.match(stripped_line):
            return True
    return False

def is_term_header(line: str) -> bool:
    """Bir satırın kurallara göre bir terim başlığı olup olmadığını belirler."""
    stripped_line = line.strip()
    if not stripped_line or len(stripped_line) < MIN_TERM_LENGTH:
        return False
    if is_page_header_or_footer(stripped_line) or stripped_line in SECTION_EXCLUDE_TERMS:
        return False
    
    # Bir terim başlığı, küçük harf içermeyen ve tamamen büyük harflerden oluşan bir yapıdadır.
    if not stripped_line.isupper() or re.search(r'[a-zçğıöşü]', stripped_line):
        return False

    if len(stripped_line.split()) > MAX_WORDS_IN_TERM:
        return False
        
    if stripped_line.startswith("Bkz."):
        return False
        
    return True

def process_definition(lines: List[str]) -> str:
    """Tanım satırlarını tek ve temiz bir dizeye birleştirir."""
    full_def = " ".join(line.strip() for line in lines if line.strip())
    # Sona eklenen dipnot numaralarını ve ekstra boşlukları kaldır
    full_def = re.sub(r'\s+\d+\s*$', '', full_def)
    return full_def

# --- Ana Ayrıştırma Fonksiyonu ---

def parse_financial_dictionary(pdf_path: str) -> List[Dict[str, str]]:
    """
    Bir finans sözlüğü PDF'sini pdfplumber ve durum makinesi kullanarak ayrıştırır.
    Bu yöntem, metin ve boşlukların doğruluğunu önemli ölçüde artırır.
    """
    if not os.path.exists(pdf_path):
        logging.error(f"Dosya bulunamadı: {pdf_path}")
        return []

    logging.info(f"PDF ayrıştırılıyor: {pdf_path}")
    
    entries: List[Dict[str, str]] = []
    state = ParserState.SEARCHING_FOR_TERM
    current_term: Optional[str] = None
    current_def_lines: List[str] = []

    def flush_entry():
        """Mevcut ayrıştırılmış girdiyi işleyip kaydeder."""
        nonlocal current_term, current_def_lines, state, entries
        if current_term and current_def_lines:
            definition = process_definition(current_def_lines)
            if len(definition) >= MIN_DEFINITION_LENGTH:
                entries.append({"term": current_term, "definition": definition})
                logging.debug(f"Terim çıkarıldı: {current_term[:60]}...")
        current_term = None
        current_def_lines = []
        state = ParserState.SEARCHING_FOR_TERM

    try:
        with pdfplumber.open(pdf_path) as pdf:
            logging.info(f"PDF {len(pdf.pages)} sayfa ile başarıyla yüklendi.")
            for page_num, page in enumerate(pdf.pages, 1):
                logging.info(f"Sayfa işleniyor {page_num}/{len(pdf.pages)}")
                
                # pdfplumber.extract_text, boşlukları daha iyi korur.
                text = page.extract_text(x_tolerance=2, y_tolerance=2)
                if not text:
                    continue

                lines = text.split('\n')

                for line in lines:
                    cleaned_line = clean_text(line)
                    
                    if not cleaned_line or is_page_header_or_footer(cleaned_line):
                        continue

                    if is_term_header(cleaned_line):
                        flush_entry()
                        current_term = cleaned_line
                        state = ParserState.READING_DEFINITION
                    elif state == ParserState.READING_DEFINITION:
                        # Tanımın sonunu belirtmek için boş bir satır veya yeni bir terim ara
                        if not line.strip() and current_def_lines:
                            flush_entry()
                        elif line.strip():
                            current_def_lines.append(cleaned_line)
                            
    except Exception as e:
        logging.error(f"PDF işlenirken bir hata oluştu: {e}")
        return []

    flush_entry()  # Döngüden sonra kalan son girdiyi de kaydet

    logging.info(f"Ayrıştırma tamamlandı. Toplam {len(entries)} terim çıkarıldı.")
    return entries

# --- Ana Çalıştırma Bloğu ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Türkçe bir finans sözlüğü PDF'sini JSON dosyasına ayrıştırır."
    )
    # Argümanları önceki betiğinizle uyumlu hale getirdim
    parser.add_argument(
        "--pdf",
        dest="pdf_path",
        required=True,
        help="Girdi PDF dosyasının yolu."
    )
    parser.add_argument(
        "--out",
        dest="output_path",
        default="financial_dictionary.json",
        help="Çıktı JSON dosyasının yolu."
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Detaylı (DEBUG) loglamayı etkinleştirir."
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    extracted_data = parse_financial_dictionary(args.pdf_path)

    if extracted_data:
        try:
            output_dir = os.path.dirname(args.output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            
            with open(args.output_path, "w", encoding="utf-8") as f:
                json.dump(extracted_data, f, ensure_ascii=False, indent=2)
            logging.info(f"Başarıyla {len(extracted_data)} terim {args.output_path} dosyasına kaydedildi.")
        except IOError as e:
            logging.error(f"Çıktı dosyasına yazılamadı {args.output_path}. Hata: {e}")