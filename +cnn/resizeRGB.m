function out = resizeRGB(img,side)
% Bilinear interpolation uses four neighboring pixels for each output pixel.
% Resize the entire image using base MATLAB.
if size(img,3)==1, img=repmat(img,1,1,3); end
assert(isa(img,'uint8') && size(img,3)==3,'Expected an 8-bit RGB or grayscale image.');
[h,w,~] = size(img);
rows = min(h,max(1,((1:side)-0.5)*h/side+0.5)).';
cols = min(w,max(1,((1:side)-0.5)*w/side+0.5));
r = floor(rows); c = floor(cols);
dy = single(rows-r); dx = single(cols-c);
img = single(img);
vertical = (1-dy).*img(r,:,:) + dy.*img(min(h,r+1),:,:);
out = uint8((1-dx).*vertical(:,c,:) + dx.*vertical(:,min(w,c+1),:));
end
