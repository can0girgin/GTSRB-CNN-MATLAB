function X = normalize(pixels)
% Center and scale each image using its own mean and standard deviation.
% Set a lower bound on the divisor for low-contrast images.
X = single(pixels)/255;
X = X - mean(X,[1 2 3]);
X = X ./ max(sqrt(mean(X.^2,[1 2 3])),single(0.05));
end
