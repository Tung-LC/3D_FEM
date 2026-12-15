function INTF = Calculate_Internal_Force(Dof , ElmNum , LK , ElmU)
%ElmU 是 local座標的位移量
%LK是元素座標的剛性矩陣
%NodeChangePara 是變形過後的節點位置
%ITNF 是 內力
INTF = zeros(Dof*2 , ElmNum);
for i=1:1:ElmNum
INTF(:,i) = LK(:,:,i)*ElmU(:,i);
end