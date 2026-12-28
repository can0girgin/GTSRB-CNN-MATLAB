function [trainIdx,valIdx,track] = splitTracks(paths,y,mode,seed)
% Train/20/00020_00000_00002.png -> Train/20/00020_00000
% Bir levhanın farklı kareleri birlikte seçiliyor. Bölme her sınıf için ayrı.
paths = string(paths(:));
group = regexprep(paths,'_[0-9]+\.png$','');
assert(numel(paths)==numel(y) && all(group~=paths),'GTSRB seri adları bekleniyor.');
[~,~,track] = unique(group);
previous = rng;
resetRng = onCleanup(@()rng(previous)); %#ok<NASGU>
rng(seed,'twister');
trainIdx = false(numel(y),1);
valIdx = false(numel(y),1);
for cls=unique(y(:)).'
    ids = unique(track(y(:)==cls));
    ids = ids(randperm(numel(ids)));
    nVal = max(1,round(0.2*numel(ids)));
    assert(numel(ids)>nVal,'Her sınıfta en az iki farklı seri gerekiyor.');
    nTrain = numel(ids)-nVal;
    switch mode
        case 'demo'
            nTrain=min(3,nTrain); nVal=1;
        case 'full'
            % Tüm seriler kullanılır.
        otherwise
            error('Mod demo veya full olmalı.');
    end
    valIdx = valIdx | ismember(track,ids(1:nVal));
    trainIdx = trainIdx | ismember(track,ids(nVal+(1:nTrain)));
end
assert(isempty(intersect(track(trainIdx),track(valIdx))),'Seri sızıntısı tespit edildi.');
trainIdx = find(trainIdx).';
valIdx = find(valIdx).';
end
