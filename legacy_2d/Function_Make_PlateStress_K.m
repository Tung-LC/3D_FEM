function [K , J] = Function_Make_PlateStress_K(YoungsModuls,PossionRatio,xPvec,yPvec,h,order)
%[K , J] = Function_Make_PlateStress_K(YoungsModuls,PossionRatio,xPvec,yPvec,h,order)
%xPvec與yPvec為N*1的向量矩陣 , 代表X與Y的位置座標 , 從左下角逆時針旋轉的位置

syms ksi eta
v = PossionRatio;
E = YoungsModuls*[1/(1-v^2) , v , 0 ; v , 1/(1-v^2) , 0 ; 0 , 0 , 1/(2*(1+v))];
%h = 1;
N1 = 1/4*(1-ksi)*(1-eta);
N2 = 1/4*(1+ksi)*(1-eta);
N3 = 1/4*(1+ksi)*(1+eta);
N4 = 1/4*(1-ksi)*(1+eta);
N = [N1 , N2 , N3 , N4];
DiffksiN = diff(N , ksi);
DiffksiN = simplify(DiffksiN);
%disp('DiffksiN = ');
%disp(DiffksiN);
DiffetaN = diff(N , eta);
DiffetaN = simplify(DiffetaN);
%disp('DiffetaN = ');
%disp(DiffetaN);

%舊式算法
%{
%N_ksi = [diff(N1,ksi) , diff(N2,ksi) , diff(N3,ksi) , diff(N4 , ksi)];
%N_ksi = simplify(N_ksi);
%disp(N_ksi);
%N_eta = [diff(N1,eta) , diff(N2,eta) , diff(N3,eta) , diff(N4 , eta)];
%N_eta = simplify(N_eta);
%disp(N_eta);
%}

%Jocobian matrix
J = [DiffksiN ; DiffetaN]*[xPvec ,yPvec];
J = simplify(J);
%disp('J = ');
%disp(J);

%inverse of Jocobian matrix
Jinv = inv(J);
Jinv = simplify(Jinv);
%disp('Jinv ');
%disp(Jinv);

%對xy分別偏微分的N pNi/px , pNi/py , p是偏微分
i = 1:4;
DiffxyN(:,i) = Jinv*[DiffksiN(i) ; DiffetaN(i)];
DiffxyN = simplify(DiffxyN);
%disp('DiffkxyN = ');
%disp(DiffxyN);

%strain-displacement matrix
B(1,[1,3,5,7]) = DiffxyN(1,:);
B(2,[2,4,6,8]) = DiffxyN(2,:);
B(3,[1,3,5,7]) = DiffxyN(2,:);
B(3,[2,4,6,8]) = DiffxyN(1,:);
B = simplify(B);
%disp('B = ');
%disp(B);

K = zeros(8,8);%元素剛性矩陣
Btrans = B.';%B轉置矩陣
Kmatrix = Btrans*E*B*det(J)*h;%還未積分的K矩陣
for i = 1:1:8
    for j = 1:1:8        
        %disp(Kmatrix);
        %Gaussian_eta = subs(Kmatrix(1,1) , eta ,-1/sqrt(3))+subs(Kmatrix(1,1), eta , 1/sqrt(3));%對eta做高斯積分
        Gaussian_eta = Function_Gaussian_Integral(Kmatrix(i,j) , eta , order);%對eta做高斯積分
        %disp(Gaussian_eta);
        Gaussian_eta_ksi = Function_Gaussian_Integral(Gaussian_eta , ksi , order);%對ksi做高斯積分
        Kseq = simplify(Gaussian_eta_ksi);%K的其中一個序列運算完之後,組合進去K
        K(i,j) = Kseq;
    end
end