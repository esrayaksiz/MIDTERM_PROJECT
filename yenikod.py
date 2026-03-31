import pandas as pd
import os
import glob

dataset_path = 'Dataset'

# Sözlüğü daha da genişletelim (Hatalı yazımları da ekleyelim)
column_map = {
    'Dosya adı': 'File name', 'Dosya Adi': 'File name', 'Dosya_Adi': 'File name', 'file name': 'File name',
    'Cinsiyet': 'Gender', 'Yas': 'Age', 'Yaş': 'Age', 'age': 'Age', 'gender': 'Gender',
    'Duygu': 'Feeling', 'His': 'Feeling', 'feeling': 'Feeling', 'Mood': 'Feeling',
    'Cumle_No': 'Sentence_No', 'Cümle No': 'Sentence_No', 'No': 'Sentence_No'
}

all_dataframes = []
group_folders = [f for f in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, f))]

print(f"--- DETAYLI TARAMA BAŞLADI ---")

for folder in group_folders:
    folder_path = os.path.join(dataset_path, folder)
    # Excel veya CSV dosyalarını ara
    excel_files = glob.glob(os.path.join(folder_path, "*.xls*")) + glob.glob(os.path.join(folder_path, "*.csv"))
    
    if not excel_files:
        print(f"DIKKAT: {folder} klasöründe Excel veya CSV dosyası BULUNAMADI.")
        continue
    
    try:
        # Uzantıya göre oku
        if excel_files[0].endswith('.csv'):
            df = pd.read_csv(excel_files[0])
        else:
            df = pd.read_excel(excel_files[0])
            
        df.columns = df.columns.str.strip()
        df = df.rename(columns=column_map)
        
        # 'File name' sütunu hala yoksa, ilk sütunu 'File name' kabul etmeyi deneyelim
        if 'File name' not in df.columns:
            df = df.rename(columns={df.columns[0]: 'File name'})

        # Dosya yolunu ekle
        df['file_full_path'] = df['File name'].apply(lambda x: os.path.join(folder_path, str(x).strip()))
        df['Group_ID'] = folder
        all_dataframes.append(df)
        
    except Exception as e:
        print(f"HATA: {folder} klasörü işlenirken bir sorun oluştu: {e}")

if all_dataframes:
    main_df = pd.concat(all_dataframes, ignore_index=True)
    print(f"\nISLEM TAMAM: Toplam {len(main_df)} satır veri toplandı.")

# 703 satırlık dev tabloyu tek bir Excel dosyası olarak kaydet
main_df.to_excel("Tum_Gruplar_Birlesik_MetaData.xlsx", index=False)

print("\nTEBRİKLER! 'Tum_Gruplar_Birlesik_MetaData.xlsx' dosyası klasöründe oluşturuldu.")


import librosa
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft

def calculate_autocorrelation_f0(y, sr, frame_length=1024, hop_length=512):
    # 1. Pencereleme (20-30ms arası için 1024 örnek uygun)
    # Sadece enerjisi yüksek (sesli) bölgeleri alalım
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    thres = np.mean(rms) * 0.5 # Basit bir sesli bölge eşiği
    
    f0_list = []
    
    # Döngü ile pencereleri gezelim
    for i in range(0, len(y) - frame_length, hop_length):
        window = y[i:i + frame_length]
        
        # Eğer bu pencere sessizse atla (Yönerge: Sadece sesli bölgeler)
        if np.mean(window**2) < thres:
            continue
            
        # 2. Otokorelasyon Formülü: R(tau) = sum(x[n] * x[n-tau])
        corr = np.correlate(window, window, mode='full')
        corr = corr[len(corr)//2:] # Sadece pozitif gecikmeler
        
        # İlk tepe noktasını bul (Pitch tespiti)
        # İnsan sesi aralığına kısıtlayalım (80Hz - 450Hz)
        d_min = sr // 450
        d_max = sr // 80
        
        if len(corr) > d_max:
            peak = np.argmax(corr[d_min:d_max]) + d_min
            f0_list.append(sr / peak)
            
    return np.mean(f0_list) if f0_list else None

def plot_comparison(file_path):
    y, sr = librosa.load(file_path, sr=None)
    y = librosa.util.normalize(y)
    window = y[len(y)//2 : len(y)//2 + 1024] # Orta kısımdan bir pencere
    
    plt.figure(figsize=(12, 5))
    
    # Sol Grafik: Otokorelasyon
    plt.subplot(1, 2, 1)
    corr = np.correlate(window, window, mode='full')
    plt.plot(corr[len(corr)//2:])
    plt.title("Otokorelasyon Fonksiyonu R(τ)")
    plt.xlabel("Gecikme (Lag)")
    
    # Sağ Grafik: FFT Spektrumu
    plt.subplot(1, 2, 2)
    X = fft(window)
    freqs = np.fft.fftfreq(len(window), 1/sr)
    plt.plot(freqs[:len(freqs)//2], np.abs(X)[:len(freqs)//2])
    plt.title("FFT Spektrumu |X(f)|")
    plt.xlabel("Frekans (Hz)")
    plt.xlim(0, 1000)
    
    plt.tight_layout()
    plt.show()

# --- ANA DÖNGÜ VE İŞLEME ---
print("\n--- Ödev Gereksinimlerine Uygun Analiz Başladı ---")
main_df['F0'] = np.nan
main_df['ZCR'] = np.nan
main_df['STE'] = np.nan

# Örnek görselleştirme (İlk başarılı dosya için)
visualized = False

for index, row in main_df.iterrows():
    try:
        y, sr = librosa.load(row['file_full_path'], sr=None)
        
        # 1. Ortalama F0 (Otokorelasyon ile)
        f0 = calculate_autocorrelation_f0(y, sr)
        
        # 2. Ortalama ZCR
        zcr = np.mean(librosa.feature.zero_crossing_rate(y))
        
        # 3. Enerji Dağılımı (STE)
        ste = np.mean(librosa.feature.rms(y=y))
        
        main_df.at[index, 'F0'] = f0
        main_df.at[index, 'ZCR'] = zcr
        main_df.at[index, 'STE'] = ste
        
        # Rapor için ilk geçerli dosyada grafiği çiz
        if not visualized and f0 is not None:
            print(f"Rapor için görselleştirme oluşturuluyor: {row['File name']}")
            plot_comparison(row['file_full_path'])
            visualized = True
            
    except:
        continue

    if (index + 1) % 50 == 0:
        print(f"> {index + 1} dosya işlendi...")

main_df.to_excel("Odev_Uyumlu_Final_Veriler.xlsx", index=False)
print("\nİşlem bitti! Excel ve grafik hazır.")

# Analiz edilen ana tabloyu final_df olarak tanımlayalım
if 'F0' in main_df.columns:
    final_df = main_df.dropna(subset=['F0']).copy()

    # 🔥 BURAYA EKLE
    final_df['Gender'] = final_df['Gender'].astype(str).str.strip().str.upper()

    label_mapping = {
        'M': 'E', 'MALE': 'E',
        'F': 'K', 'FEMALE': 'K',
        'CHILD': 'C'
    }

    final_df['Gender'] = final_df['Gender'].replace(label_mapping)

    final_df = final_df[final_df['Gender'].isin(['E', 'K', 'C'])]

else:
    print("HATA: F0 sütunu bulunamadı, önce analiz kodunu çalıştırın!")

# --- SINIFLANDIRMA TAHMİNLERİNİ ÖNCEDEN YAP (istatistik tablosunda success için gerekli) ---
def classify_gender(f0):
    if f0 < 224:
        return 'E'
    elif 224 <= f0 < 298:
        return 'K'
    else:
        return 'C'

final_df['Prediction'] = final_df['F0'].apply(classify_gender)

# Cinsiyete göre istatistikleri hesapla
stats = final_df.groupby('Gender')['F0'].agg(['mean', 'std', 'count']).reset_index()

# Her sınıf için ayrı başarı oranını hesapla ve tabloya ekle
per_class_accuracy = final_df.groupby('Gender').apply(
    lambda g: (g['Gender'] == g['Prediction']).mean() * 100
).reset_index()
per_class_accuracy.columns = ['Gender', 'Success (%)']

stats = stats.merge(per_class_accuracy, on='Gender')

# Sütun isimlerini güzelleştirelim
stats.columns = ['Cinsiyet', 'Ortalama F0 (Hz)', 'Standart Sapma', 'Örnek Sayısı', 'Success (%)']

# Success sütununu yüzde formatında yuvarla
stats['Success (%)'] = stats['Success (%)'].round(2)

print("\n--- RAPOR İÇİN İSTATİSTİKSEL BULGULAR TABLOSU ---")
print(stats)

# Bu tabloyu da Excel olarak kaydedelim
stats.to_excel("Rapor_Istatistik_Tablosu.xlsx", index=False)

# --- 1. VERİ TEMİZLEME VE HAZIRLIK ---
# Cinsiyet sütununda E, K, C dışındaki hatalı (NaN veya boş) değerleri atalım
final_df = final_df[final_df['Gender'].isin(['E', 'K', 'C'])].copy()

# --- 2. SINIFLANDIRMA (Tahminler istatistik tablosu için yukarıda zaten yapıldı) ---

# Başarı oranını hesapla
accuracy = (final_df['Gender'] == final_df['Prediction']).mean() * 100
print(f"\n--- SINIFLANDIRMA SONUCU ---")
print(f"Güncellenmiş Başarı Oranı: %{accuracy:.2f}")

# --- 3. CONFUSION MATRIX GÖRSELLEŞTİRME ---
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

labels = ['E', 'K', 'C']
try:
    # Matrisi hesapla
    cm = confusion_matrix(final_df['Gender'], final_df['Prediction'], labels=labels)

    # Grafiği çiz
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Blues')
    plt.xlabel('Tahmin Edilen (Predicted)')
    plt.ylabel('Gerçek (Actual)')
    plt.title(f'Confusion Matrix (Accuracy: %{accuracy:.2f})')
    
    # Grafiği hem göster hem de dosyaya kaydet (Raporuna eklemek için kolaylık olur)
    plt.savefig("Confusion_Matrix.png")
    plt.show()
    
    print("\nDetaylı Sınıflandırma Raporu:")
    print(classification_report(final_df['Gender'], final_df['Prediction'], target_names=labels))

except Exception as e:
    print(f"Görselleştirme sırasında bir hata oluştu: {e}")


import seaborn as sns
import matplotlib.pyplot as plt

# --- 1. ETİKET TEMİZLEME (Kritik Adım) ---
# Gruplardan gelen farklı yazımları tek tipleştirelim
label_mapping = {
    'M': 'E', 'Male': 'E', 'm': 'E',
    'F': 'K', 'Female': 'K', 'f': 'K', 'k': 'K',
    'Child': 'C', 'C ': 'C', 'c': 'C'
}
final_df['Gender'] = final_df['Gender'].replace(label_mapping)

# Sadece ana sınıfları (E, K, C) içeren veriyi filtreleyelim
plot_df = final_df[final_df['Gender'].isin(['E', 'K', 'C'])].copy()

# --- 2. F0 DAĞILIMI VE EŞİK DEĞERLERİ GRAFİĞİ ---
plt.figure(figsize=(10, 6))
sns.kdeplot(data=plot_df, x='F0', hue='Gender', fill=True, palette='viridis', common_norm=False)

# Belirlediğin eşik değerlerini (Thresholds) grafiğe çizgi olarak ekleyelim
plt.axvline(x=166, color='red', linestyle='--', label='Eşik 1: 166 Hz (E-K)')
plt.axvline(x=230, color='orange', linestyle='--', label='Eşik 2: 230 Hz (K-C)')

plt.title("Cinsiyetlere Göre F0 Dağılımı ve Tahmin Eşikleri")
plt.xlabel("Temel Frekans (F0) - Hz")
plt.ylabel("Yoğunluk (Density)")
plt.legend()
plt.savefig("F0_Dagilim_Grafigi.png")
plt.show()

# --- 3. ZCR VE STE DAĞILIMLARI (Yönerge B fıkrası için) ---
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# ZCR Grafiği
sns.kdeplot(data=plot_df, x='ZCR', hue='Gender', fill=True, ax=axes[0], palette='magma')
axes[0].set_title("Cinsiyetlere Göre ZCR Dağılımı")

# STE (Enerji) Grafiği
sns.kdeplot(data=plot_df, x='STE', hue='Gender', fill=True, ax=axes[1], palette='rocket')
axes[1].set_title("Cinsiyetlere Göre Enerji (STE) Dağılımı")

plt.tight_layout()
plt.savefig("ZCR_STE_Dagilim_Grafikleri.png")
plt.show()

print("\nGRAFİKLER HAZIR: 'F0_Dagilim_Grafigi.png' ve 'ZCR_STE_Dagilim_Grafikleri.png' dosyalarını kontrol et.")