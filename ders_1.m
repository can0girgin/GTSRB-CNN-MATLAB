%% 1. Bir pikselin hesabı — sec_8_CNN.pdf, s. 5'teki X ve W
% Bu dosyayı MATLAB'da aç. Her %% bölümünde Ctrl+Enter ile ilerle.
% X satır x sütun, K ise görüntünün üzerinde gezen filtre.
clearvars
clc
cd(fileparts(mfilename('fullpath')))
X = [1 2 0; 5 6 7; 9 0 1]
K = [1 2; 3 0]
b = 0;

% Filtre sol üstte. .* aynı konumdaki elemanları çarpar.
parca = X(1:2,1:2)
carpimlar = parca .* K
ilkDeger = sum(carpimlar(:)) + b    % 1 + 4 + 15 + 0 = 20

%% 2. Filtreyi kaydır. Önce Y(1,2)'yi kâğıtta hesapla.
Y = zeros(2,2);
for i = 1:2
    for j = 1:2
        parca = X(i:i+1,j:j+1);
        Y(i,j) = sum(sum(parca .* K)) + b;
    end
end
disp(Y)
assert(isequal(Y,[20 20;44 20]))
% Eğitimde hız için aynı hesabı matris çarpımıyla yapıyoruz.
assert(isequal(Y,cnn.Conv2D.forward(X,K,b,0,1)))

%% 3. Padding ve stride — dört kenara birer sıfır ekle, ikişer ilerle
Xp = zeros(5);
Xp(2:4,2:4) = X
Yp = cnn.Conv2D.forward(X,K,b,1,2)
% floor((3 + 2*1 - 2) / 2) + 1 = 2
assert(isequal(Yp,[0 6;10 20]))

%% 4. ReLU ve max pooling — negatif bir değer oluşsun diye bias'ı değiştir
Z = Y - 25
A = cnn.ReLU.forward(Z)
[P, secim] = cnn.MaxPool2D.forward(A)
% P'ye gelen türev 1 ise, bu türev sadece kazanan hücreye gider.
dA = cnn.MaxPool2D.backward(1,secim)
dZ = cnn.ReLU.backward(dA,Z)
[dK,db,dX] = cnn.Conv2D.backward(dZ,X,K,0,1)
% Kazanan sol alt pencere [5 6;9 0]. Filtrenin türevi bu penceredir.
assert(P==19 && isequal(dK,[5 6;9 0]) && db==1)

%% 5. Bir filtre üç kanalda nasıl çalışır?
renkli = cat(3,X,2*X,3*X);
filtre = cat(3,K,K,K);
tekHarita = cnn.Conv2D.forward(renkli,filtre,1,0,1)
assert(isequal(tekHarita,6*Y+1))

%% 6. Sınıf skorlarını olasılığa çevir
% Burada yalnızca üç örnek skor var. Gerçek ağda 43 skor bulunuyor.
skor = [2; 1; -1];
gercekSinif = 1;
[kayip,olasilik,dSkor] = cnn.loss(skor,gercekSinif)
assert(abs(sum(olasilik)-1)<1e-12)
