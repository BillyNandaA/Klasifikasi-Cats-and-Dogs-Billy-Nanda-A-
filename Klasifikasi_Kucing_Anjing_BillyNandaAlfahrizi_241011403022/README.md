# Klasifikasi Gambar Kucing dan Anjing dengan TensorFlow

Nama : Billy Nanda Alfahrizi
NIM : 241011403022
Mata Kuliah : Machine Learning

## Deskripsi

Latihan klasifikasi gambar menggunakan TensorFlow (Keras). Dataset pada latihan asli diganti dengan dataset Cats and Dogs. Model dilatih untuk membedakan dua kelas: `cat` dan `dog`.

## Dataset

| Bagian | cat | dog | Total |
|--------|-----|-----|-------|
| train  | 95  | 180 | 275   |
| val    | 24  | 46  | 70    |

Gambar dibaca langsung dari folder `dataset/train` dan `dataset/val` (nama subfolder menjadi label). Berkas `train.csv` dan `val.csv` berisi daftar gambar beserta labelnya (0 = cat, 1 = dog). Semua gambar diubah ukurannya menjadi 128 x 128 piksel. Jumlah kelas tidak seimbang, jadi saat pelatihan dipakai `class_weight`.

## Struktur Folder

```
.
├── dataset/
│   ├── train/ (cat, dog)
│   ├── val/ (cat, dog)
│   ├── train.csv
│   └── val.csv
├── hasil/
│   ├── contoh_gambar.png
│   ├── kurva_cnn.png
│   ├── kurva_ann.png
│   ├── confusion_matrix_cnn.png
│   ├── confusion_matrix_ann.png
│   ├── confusion_matrix_ensemble.png
│   ├── contoh_prediksi.png
│   ├── perbandingan_model.csv
│   └── model_cnn.keras
├── klasifikasi_kucing_anjing.ipynb
├── requirements.txt
└── README.md
```

## Cara Menjalankan

```
pip install -r requirements.txt
jupyter notebook klasifikasi_kucing_anjing.ipynb
```

Jalankan semua sel dari atas ke bawah. Notebook harus dibuka dari folder proyek ini agar path `dataset/` terbaca.

## Model

CNN (Sequential):

- augmentasi: RandomFlip, RandomRotation, RandomZoom
- Rescaling 1/255
- 4 blok Conv2D (32, 64, 128, 128 filter, kernel 3x3, ReLU) masing-masing diikuti MaxPooling2D
- Dropout 0.4, Flatten, Dense 64 (ReLU), Dropout 0.3
- Dense 1 (sigmoid)
- optimizer Adam, loss binary crossentropy
- EarlyStopping (val_accuracy) dan ReduceLROnPlateau

ANN pembanding: Rescaling, Flatten, Dense 256, Dense 128, Dense 1 (sigmoid), dengan data dan pengaturan pelatihan yang sama.

Ensemble: rata-rata probabilitas dari 3 CNN dengan inisialisasi bobot (seed) berbeda.

## Hasil

| Model          | Akurasi Train | Akurasi Validasi | Selisih (Train - Val) | Parameter |
|----------------|---------------|------------------|-----------------------|-----------|
| ANN            | 0.6945        | 0.6571           | 0.0374                | 12.616.193 |
| CNN tunggal    | 0.6873        | 0.7714           | -0.0842               | 765.249   |
| Ensemble 3 CNN | 0.8400        | 0.7714           | 0.0686                | 3 x 765.249 |

Nilai lengkap ada di `hasil/perbandingan_model.csv`. Akurasi train dihitung tanpa augmentasi dengan bobot terbaik hasil EarlyStopping. Jumlah data validasi hanya 70 gambar, sehingga satu gambar mengubah akurasi sekitar 1,4 persen dan hasil bisa sedikit berbeda di setiap kali pelatihan.

Laporan klasifikasi pada data validasi:

| Model          | Recall cat | Recall dog | F1 macro |
|----------------|------------|------------|----------|
| ANN            | 0.1250     | 0.9348     | 0.4909   |
| CNN tunggal    | 0.7083     | 0.8043     | 0.7511   |
| Ensemble 3 CNN | 0.4583     | 0.9348     | 0.7110   |

## Perbedaan CNN dan ANN

| Aspek | ANN (fully connected) | CNN |
|-------|-----------------------|-----|
| Input | Gambar diratakan menjadi satu vektor, susunan piksel hilang | Gambar tetap berbentuk matriks, hubungan antar piksel yang berdekatan terjaga |
| Bobot | Setiap neuron terhubung ke semua piksel | Filter kecil yang bobotnya dipakai bersama di seluruh gambar |
| Jumlah parameter | Besar (12,6 juta pada percobaan ini) | Jauh lebih kecil (765 ribu) |
| Fitur | Tidak mengekstrak pola lokal | Belajar tepi, tekstur, lalu bentuk bagian objek secara bertahap |
| Posisi objek | Peka terhadap pergeseran objek | Lebih tahan karena konvolusi dan pooling |
| Hasil di sini | 65,7 persen, sama dengan menebak "dog" terus (46 dari 70) | 77,1 persen |

## Ensemble dan Overfitting

Overfitting terjadi ketika model terlalu hafal data latih sehingga akurasi train tinggi tetapi akurasi validasi tertinggal. Tandanya adalah selisih train dan validasi yang melebar, atau loss validasi naik sementara loss train terus turun. Pada `hasil/kurva_cnn.png` loss validasi mulai naik setelah sekitar epoch 18 sementara loss train terus turun, sehingga EarlyStopping menghentikan pelatihan dan mengembalikan bobot terbaik.

Cara menekan overfitting yang dipakai di latihan ini: augmentasi data, Dropout, EarlyStopping, dan model yang lebih kecil dari ANN.

Ensemble menggabungkan beberapa model agar kesalahan acak masing-masing saling meredam (variance turun). Pada percobaan ini akurasi validasi ensemble sama dengan CNN tunggal (0,7714), sedangkan akurasi train naik menjadi 0,84 sehingga selisihnya melebar. Dengan data latih hanya 275 gambar, anggota ensemble sama-sama terbatas oleh data, jadi keuntungan ensemble kecil. Ensemble paling membantu pada model dengan variance tinggi dan anggota yang beragam.

## Kesimpulan

CNN lebih cocok untuk klasifikasi gambar dibanding ANN: akurasinya lebih tinggi dengan parameter yang jauh lebih sedikit. Dataset yang kecil dan tidak seimbang membatasi akurasi model yang dilatih dari awal, dan memperbesar dataset atau memakai transfer learning adalah langkah lanjutan yang paling masuk akal.
