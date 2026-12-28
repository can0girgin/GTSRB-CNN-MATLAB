function X = normalize(pixels)
% Her görüntüyü kendi ortalaması ve standart sapması ile ölçekle.
% Gece çekilmiş görüntülerde çok küçük bir sayıya bölmeyi önle.
X = single(pixels)/255;
X = X - mean(X,[1 2 3]);
X = X ./ max(sqrt(mean(X.^2,[1 2 3])),single(0.05));
end
