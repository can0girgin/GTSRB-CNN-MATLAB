function [X,y,paths] = prepare_data(split,root)
% Train ve Test bağımsız hazırlanır. Aynı dosya ikinci seferde önbellekten gelir.
% Kullanım: [X,y,paths] = prepare_data('Train');
if nargin<2, root = fileparts(mfilename('fullpath')); end
split = validatestring(split,{'Train','Test'});
dataDir = fullfile(root,'data');
cacheFile = fullfile(dataDir,[split '_32.mat']);
if isfile(cacheFile)
    data = load(cacheFile,'X','y','paths');
    X = data.X; y = data.y; paths = data.paths;
    checkData(X,y,paths,split)
    return
end

% GTSRB.zip içindeki Train.csv ve Test.csv gerçek görüntü yollarını veriyor.
% Önceden açılmış veri de doğrudan kullanılabilir.
folder = dataDir;
if ~isfile(fullfile(folder,[split '.csv']))
    archive = fullfile(dataDir,'GTSRB.zip');
    assert(isfile(archive),'GTSRB.zip veya açılmış GTSRB dosyaları data klasöründe olmalı.');
    folder = fullfile(dataDir,'raw');
    ready = fullfile(folder,'gtsrb_complete.txt');
    if ~isfile(ready)
        fprintf('GTSRB arşivi data/raw içine açılıyor. Bu adım bir kez çalışır.\n');
        if ~isfolder(folder), mkdir(folder); end
        unzip(archive,folder);
        f = fopen(ready,'w');
        assert(f>=0,'Veri açma işlemi işaretlenemedi.');
        fprintf(f,'GTSRB');
        fclose(f);
    end
end
T = readtable(fullfile(folder,[split '.csv']),'TextType','string','VariableNamingRule','preserve');
paths = T.Path;
y = double(T.ClassId(:)).' + 1;    % ClassId 0..42 -> MATLAB 1..43
N = height(T);
X = zeros(32,32,3,N,'uint8');
for i = 1:N
    rgb = imread(fullfile(folder,paths(i)));
    X(:,:,:,i) = cnn.resizeRGB(rgb,32);
    if mod(i,5000)==0 || i==N
        fprintf('%s: %d/%d\n',split,i,N);
    end
end
checkData(X,y,paths,split)
save(cacheFile,'X','y','paths','-v7','-nocompression');
end

function checkData(X,y,paths,split)
N = 39209;
if strcmp(split,'Test'), N=12630; end
assert(isequal(size(X),[32 32 3 N]) && isa(X,'uint8') && isequal(size(y),[1 N]) ...
    && isequal(unique(y),1:43) && numel(unique(paths))==N,'GTSRB boyutları veya etiketleri geçersiz.');
end
