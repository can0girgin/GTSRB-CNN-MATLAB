function [X,y,paths] = prepare_data(split,root)
% Prepare each split separately. Reuse its cached images on later runs.
% Usage: [X,y,paths] = prepare_data('Train');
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

% Train.csv and Test.csv contain paths relative to the root of the archive.
% Use an extracted dataset directly if its CSV files are in data/.
folder = dataDir;
if ~isfile(fullfile(folder,[split '.csv']))
    archive = fullfile(dataDir,'GTSRB.zip');
    assert(isfile(archive),'Place GTSRB.zip or the extracted GTSRB files in data/.');
    folder = fullfile(dataDir,'raw');
    ready = fullfile(folder,'gtsrb_complete.txt');
    if ~isfile(ready)
        fprintf('Extracting GTSRB into data/raw. This runs once.\n');
        if ~isfolder(folder), mkdir(folder); end
        unzip(archive,folder);
        f = fopen(ready,'w');
        assert(f>=0,'Could not write the extraction marker.');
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
    && isequal(unique(y),1:43) && numel(unique(paths))==N,'Invalid GTSRB dimensions or labels.');
end
