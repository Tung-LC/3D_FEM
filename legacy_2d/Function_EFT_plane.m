function EFT = Function_EFT_plane(ElmPara,Dof)
%建立Element freedom table 從已經排序過的ElmPara來找
%ElmPara應該是[編號1 節點a 節點b 節點c 節點d....;編號2 節點c 節點d......]
%從節點換到EFT 依據不同單一節點的自由度數量來設定不同的EFT
%由董亮辰編撰與製作
%{
if Dof = 4
N*Dof-(Dof-1) N*Dof-(Dof-2) N*Dof-(Dof-3)
%}
ElmNum = length(ElmPara(:,1));
EFT = zeros(ElmNum , Dof*4);%一個元素有4個節點,每個節點2個自由度
for elmnum = 1:1:ElmNum
    for Nseq = 1:1:4 %每個元素有4個節點
        for dof=(Dof-1):-1:0
            EFT(elmnum,((Nseq-1)*2+Dof-dof)) = ElmPara(elmnum,(2+Nseq-1))*Dof-dof;
        end
    end
end