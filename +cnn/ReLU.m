classdef ReLU
    methods (Static)
        function A = forward(Z)
            A = max(0,Z);
        end
        function dZ = backward(dA,Z)
            % Negatiflerde türev 0. Tam sıfırda da 0 seçiyoruz.
            dZ = dA .* (Z>0);
        end
    end
end
