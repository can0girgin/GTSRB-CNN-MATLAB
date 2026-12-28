%% 1. Gerçek bir levha seç. Satır numarası ile sınıf numarası farklıdır.
clearvars
cd(fileparts(mfilename('fullpath')))
[X,y,paths] = prepare_data('Test');
idx = find(y==15,1);   % GTSRB 14 = Dur, MATLAB indisi 15
img = X(:,:,:,idx);
disp(paths(idx))
names = cnn.names();
disp(names(y(idx)))
figure('Name','CNN adımları','Color','w')
subplot(2,3,1); image(img); axis image off; title('32×32 RGB')

%% 2. Eğitilmiş ağı yükle. Filtreden sadece bir konum seç.
S = load(fullfile('results','full','model.mat'));
net = S.bestNet;
input = cnn.normalize(img);
[scores,r] = cnn.forward(net,input);
f = 1; i = 13; j = 14;   % Bunları değiştirerek başka bölgeler dene.
K = net.K1(:,:,:,f);
patch = input(i-1:i+1,j-1:j+1,:);
% Üç kanalda da ayrı çarpım toplamı al, sonra tek bir bias ekle.
rgbTerms = squeeze(sum(patch .* K,[1 2]))
manual = sum(rgbTerms) + net.b1(f)
fromNetwork = r.Z1(i,j,f)
assert(abs(manual-fromNetwork)<1e-4)

%% 3. Öğrenilmiş filtrenin levhanın neresinde etkinleştiğine bak.
subplot(2,3,2); imagesc(r.Z1(:,:,f)); axis image off; title('Conv1')
subplot(2,3,3); imagesc(r.A1(:,:,f)); axis image off; title('ReLU')
subplot(2,3,4); imagesc(r.P1(:,:,f)); axis image off; title('16×16 pooling')
subplot(2,3,5); imagesc(r.P2(:,:,f)); axis image off; title('8×8 pooling')
% subplot renk ölçekleri ayrı. Aşağıdaki değerler iki haritayı sayısal karşılaştırır.
disp([r.Z1(i,j,f),r.A1(i,j,f)])
disp(size(r.flat))

%% 4. 43 skor -> 43 olasılık -> tahmin
[L,P,dScores] = cnn.loss(scores,y(idx));
[prob,guess] = max(P);
fprintf('Gerçek: %s | Tahmin: %s | Softmax: %.2f%% | Kayıp: %.5f\n', ...
    names(y(idx)),names(guess),100*prob,L)
subplot(2,3,6); bar(0:42,P); xlim([-1 43]); xlabel('ClassId'); title('Softmax')

%% 5. Eğitimde hata en baştaki filtreye nasıl dönüyor?
g = cnn.backward(net,r,dScores);
disp('Birinci filtrenin kırmızı kanalındaki ağırlıklar ve türevleri')
disp(K(:,:,1))
disp(g.K1(:,:,1,f))
% Bu örnekte yalnızca türevleri inceliyoruz. Testten öğrenme yapılmıyor.
