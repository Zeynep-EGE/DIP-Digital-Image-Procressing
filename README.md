# DIP - Digital Image Processing (EBLG351 Görüntü İşleme)

**Öğrenci:** Zeynep Ege Karacabey (20242013089), İstanbul Nişantaşı Üniversitesi, Bilgisayar Mühendisliği (3. sınıf)
**Ders:** Görüntü İşleme, Prof. Ulaş Vural

## Hocam için önemli  kısa not

Hocam merhaba, bu dönem haftalık laboratuvar görevlerinin bir kısmını zamanında yükleyemedim. Yeni eklediğim klasörlerin commit tarihleri 29-30 Kasım görünüyor çünkü eksikleri yeni tamamlayabildim; önceki tarihli olanlar dönemin başında yüklediklerimdir.

Gecikmenin temel sebeplerini kısaca özetlemek isterim: Dönemin başında babaannemi kaybettiğim için ilk haftalarda toparlanmakta zorlandım. İlk 5-6 hafta ödevleri kendi bilgisayarımda Visual Studio, C++ ve CUDA/OpenCV ortamında yaptım ancak sonrasında bilgisayarım arızalandı ve yaklaşık 1,5 aydır serviste (ilk tamirden de sorunlu döndüğü için tekrar göndermek zorunda kaldım). Şu an kullandığım eski bilgisayarın RAM'i düşük olduğu için Visual Studio ve CUDA ortamını kaldırmıyor, okul da eve yaklaşık 2,5 saat uzaklıkta olduğu için laboratuvarı düzenli kullanamadım. Çözüm olarak Google Colab'a geçtim fakat hesap ve GitHub senkronizasyonunu oturtmam biraz zaman aldı.

Bunlar elbette bir bahane değil ama ben yine de durumu açıklamak için yazıyorum. Eksik bıraktığım kısımlar benim sorumluluğum ama elimden geldiğince toparlamaya çalıştım.

Aşağıda hangi haftanın ne durumda olduğunu ve eksiklerimi net şekilde listeledim.

## Durum tablosu

| Hafta | Konu | Durum |
|---|---|---|
| 1 | OpenCV kurulumu, dizin okuma ve yeniden boyutlandırma | Dönem başında yüklendi (`week1`) |
| 2 | Quantizasyon ve Histogram | Dönem başında yüklenenler (`week2`). 6. görev (0.75p+20 karşılaştırması) eksik |
| 3 | Uzamsal filtreler | Dönem başında yüklendi (`week3`) |
| 4 | Kenar tespit filtreleri | Dönem başında yüklendi (`week4`) |
| 5 | Renk uzayları | Kısmen yüklendi (`week5`). 4. ve 5. görevler henüz eklenmedi |
| 6 | Hough dönüşümü | **29-30 Kasım'da eklendi** (`week6/task1 ... task5`) |
| 7 | FFT | **29-30 Kasım'da eklendi** (`week7/task1 ... task10`) |
| 8 | (ödev yok) | - |
| 9 | Renkli görüntüler | Henüz eklenmedi, eklenecek |
| 10 | Stereo görüntü | Henüz eklenmedi, eklenecek |
| 11 | - | Derste verilen ödev ders sonrası eklenecek |

## Eksik olanlar (açıkça)

- Haftalık "yaptığınız görevleri multi-threaded ve CUDA ile yeniden gerçekleştirin" ödevleri (hafta 3, 4, 5, 6): **yapılmadı.**
  Hough Line'ın CUDA ile paralel hâli de dahil. Bilgisayarım bozuk olduğu için CUDA ortamım yok .
- Hafta 6 ve 7 görevlerinde Kaggle veri setleri ve web kamerası gibi dış kaynak gerektiren kısımlar yoktu. Lenna resmi ve kendi
  ürettiğim test resimleri kullanıldı. Ki genel olarak çoğu görevde Lenna resimini kullanmayı tercih ediyorum çünkü araştırmamda bu resim ve bu dersin ilişkisi ile alakalı birkaç şey okudum ve hoşuma gittiği için hemde dersin ruhuna uyduğu için bunları kullanmayı tercih ediyorum

## Bu klasörlerdeki kodlar nasıl hazırlandı?

- Hafta 6 ve 7'yi **Google Colab'da Python ile** yaptım ama ondan önceki haftaların bazılarını c++ ile yaptım bunun nedenlerinden biri hem google colab hemde son zamanlarda hazırlamaya başladığımız TÜBİTAK 2209-A projesinde python ı bolca kullanacağım ve onu yeni yeni öğrenmeye başladığımdan . Her görev kendi defterinde (`week6/task1/task1.ipynb` gibi), çıktılarıyla birlikte duruyor.
- Kodların hazırlanmasında yapay zekâ asistanından (Claude ve Gemini) yardım aldım. Kodları kendim Colab'da çalıştırdım, çıktıları inceledim ve
  defterlerdeki yorumları ve ekleri bu çıktılara bakarak hazırladım.
- Dönem başındaki ödevler C++ / OpenCV ile yazılmıştı. Yeni eklenenler Python.

## Klasör yapısı

```
week1/ ... week5/   : dönem başında yüklenen ödevler
week6/task1-5       : Hough dönüşümü (Colab defterleri)
week7/task1-10      : FFT (Colab defterleri)
```

Zaman ayırıp bakacağınız için teşekkür ederim.
