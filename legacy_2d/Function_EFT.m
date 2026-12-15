function EFT = Function_EFT(ElmPara,Dof,NumofNode)
%建立Element freedom table 從已經排序過的ElmPara來找
%ElmPara應該是[編號1 節點a 節點b ....;編號2 節點c 節點d......]
%從節點換到EFT 依據不同單一節點的自由度數量來設定不同的EFT
%由董亮辰編撰與製作
if nargin == 2
    NumNode = 2;
    disp('內定是一個元素包含2個節點');
else
    NumNode = NumofNode;
end

%{
if Dof = 4
N*Dof-(Dof-1) N*Dof-(Dof-2) N*Dof-(Dof-3)
%}
ElmNum = length(ElmPara(:,1));
EFT = zeros(ElmNum , Dof*2);
%{
for elmnum = 1:1:ElmNum
    for dof=(Dof-1):-1:0
        seq = Dof-dof;%第一個節點位置的序列號碼
        seq2 = seq+Dof;%第二個節點位置的序列號碼(為從第一個節點結束之後開始)
        EFT(elmnum,seq) = ElmPara(elmnum,2)*Dof-dof;
        EFT(elmnum,seq2) = ElmPara(elmnum,3)*Dof-dof;
    end
end
%}
for elmnum = 1:1:ElmNum
    for Nseq = 1:1:NumNode%每個元素有2個節點
        for dof=(Dof-1):-1:0
            EFT(elmnum,((Nseq-1)*Dof+Dof-dof)) = ElmPara(elmnum,(2+Nseq-1))*Dof-dof;
        end
    end
end