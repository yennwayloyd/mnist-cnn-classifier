# Klasifikace ručně psaných číslic pomocí CNN (Keras / TensorFlow)

Projekt demonstruje vytvoření, natrénování a nasazení konvoluční neuronové sítě (CNN) na datasetu **MNIST** s interaktivní desktopovou aplikací v knihovně `Tkinter`.

## Provedená vylepšení oproti základní verzi

1. **Oddělení trénování a inference (`train.py` vs. `main.py`):**
   - Natrénovaný model se ukládá na disk (`mnist_cnn_model.keras`). Při dalším spuštění aplikace není nutné model znovu trénovat.
2. **Preprocessing vstupu podle standardu MNIST (`drawapp.py`):**
   - Obrázek nakreslený uživatelem se automaticky ořízne podle okrajů tahu (*bounding box*), zmenší se se zachováním poměru stran na 20×20 px a vycentruje do plátna 28×28 px. Tím se zásadně zvýšila přesnost rozpoznávání v praxi.
3. **Optimalizace architektury CNN:**
   - Přidány vrstvy `Dropout` pro snížení přeučení (*overfittingu*) a `EarlyStopping` pro automatické zastavení tréninku v optimálním bodě.
4. **Vylepšené uživatelské rozhraní:**
   - Zobrazení procentuální jistoty modelu a TOP 3 nejpravděpodobnějších číslic přímo v okně aplikace.

## Instalace a spuštění

1. Vytvořte a aktivujte virtuální prostředí:

       python3 -m venv .venv
       source .venv/bin/activate

2. Nainstalujte závislosti:

       pip install -r requirements.txt

3. Spusťte aplikaci:

       python main.py
