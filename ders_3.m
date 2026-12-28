%% 1. Sekiz farklı sınıftan birer eğitim görüntüsü al.
clearvars
cd(fileparts(mfilename('fullpath')))
rng(494,'twister')
[X,y] = prepare_data('Train');
ids = zeros(1,8);
for c = 1:8
    ids(c) = find(y==c,1);
end
batch = cnn.normalize(X(:,:,:,ids));
labels = y(ids);
net = cnn.initialize();
state = [];

%% 2. İlk fotoğrafta doğru sınıfın skorunu artırmak için türev neden negatif?
[scores,cache] = cnn.forward(net,batch);
[L,P,dScores] = cnn.loss(scores,labels);
% L = ortalama(-log(doğru sınıfın olasılığı))
% Doğru sınıfta (P-1)/8, diğerlerinde P/8. Her sütun bir resim.
disp([P(:,1),dScores(:,1)])
assert(abs(dScores(labels(1),1)-(P(labels(1),1)-1)/8)<1e-6)

%% 3. Aynı sekiz görüntüyü tekrar göster. Kaybı ve bir filtreyi izle.
% Burada test başarısını ölçmüyoruz. Ağ bu sekiz örneği ezberleyebilir mi?
ilkFiltre = net.K1(:,:,1,1);
kayip = zeros(21,1);
for adim = 0:20
    [scores,cache] = cnn.forward(net,batch);
    [L,P,dScores] = cnn.loss(scores,labels);
    kayip(adim+1) = L;
    [~,guess] = max(P,[],1);
    fprintf('Adım %2d | Kayıp %.4f | Doğru %d/8\n',adim,L,sum(guess==labels))
    if adim==20, break; end
    g = cnn.backward(net,cache,dScores);
    [net,state] = cnn.adam(net,g,state,0.001);
end
disp('İlk filtrenin kırmızı kanalı, önce ve sonra')
disp(ilkFiltre)
disp(net.K1(:,:,1,1))
figure('Color','w')
plot(0:20,kayip,'-o'); grid on
xlabel('Güncelleme sayısı'); ylabel('Ortalama kayıp')
% Bu ağ yalnızca çalışma alanında. Diskteki eğitilmiş model korunur.
