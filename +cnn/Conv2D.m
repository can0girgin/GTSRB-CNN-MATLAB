classdef Conv2D
    % Input: H x W x C x N. Filters: K x K x C x F. Each filter produces one output channel.
    % Compute cross-correlation without flipping the filters.
    methods (Static)
        function [Y, patches] = forward(X,W,b,pad,stride)
            [h,w,c,n] = size(X);
            [k,kw,cw,f] = size(W);
            assert(cw==c && kw==k && numel(b)==f,'Filter and channel dimensions do not match.');
            [idx,oh,ow] = cnn.Conv2D.indices(h,w,c,k,pad,stride);
            if pad>0
                padded = zeros(h+2*pad,w+2*pad,c,n,'like',X);
                padded(pad+(1:h),pad+(1:w),:,:) = X;
            else
                padded = X;
            end
            % Each column holds K*K*C values from one location in one image.
            pixels = reshape(padded,[],n);
            patches = reshape(pixels(idx(:),:),k*k*c,[]);
            filters = reshape(W,[],f);
            values = filters.' * patches + b(:);
            Y = permute(reshape(values,f,oh,ow,n),[2 3 1 4]);
        end

        function [dW,db,dX] = backward(dY,X,W,pad,stride,patches)
            [h,w,c,n] = size(X);
            k = size(W,1);
            f = size(W,4);
            if nargin<6
                [~,patches] = cnn.Conv2D.forward(X,W,zeros(f,1,'like',W),pad,stride);
            end
            % Sum contributions across all locations that share a filter.
            G = reshape(permute(dY,[3 1 2 4]),f,[]);
            dW = reshape(patches * G.',size(W));
            db = sum(G,2);
            if nargout<3
                return
            end
            idx = cnn.Conv2D.indices(h,w,c,k,pad,stride);
            dPatches = reshape(W,[],f) * G;
            dPad = zeros((h+2*pad)*(w+2*pad)*c,n,'like',X);
            % Overlapping windows contribute to the same input pixel.
            for t = 1:k*k
                rows = t:k*k:k*k*c;
                pos = idx(rows,:);
                dPad(pos(:),:) = dPad(pos(:),:) + reshape(dPatches(rows,:),[],n);
            end
            dPad = reshape(dPad,h+2*pad,w+2*pad,c,n);
            dX = dPad(pad+(1:h),pad+(1:w),:,:);
        end
    end
    methods (Static, Access=private)
        function [idx,oh,ow] = indices(h,w,c,k,pad,stride)
            assert(pad>=0 && fix(pad)==pad && stride>=1 && fix(stride)==stride,'Invalid padding or stride.');
            hp = h+2*pad;
            wp = w+2*pad;
            oh = floor((hp-k)/stride)+1;
            ow = floor((wp-k)/stride)+1;
            assert(oh>0 && ow>0,'Filter exceeds the padded input dimensions.');
            % MATLAB uses column-major indexing. Moving one column right adds hp.
            starts = (1:stride:hp-k+1).' + (0:stride:wp-k)*hp;
            offsets = (0:k-1).' + (0:k-1)*hp;
            offsets = offsets(:) + (0:c-1)*hp*wp;
            idx = offsets(:) + starts(:).';
        end
    end
end
