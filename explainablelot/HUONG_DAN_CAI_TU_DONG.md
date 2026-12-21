# Cai dat tren Windows

Giai nen toan bo du an, sau do nhap doi `CAI_DAT_TU_DONG.cmd`.
Mac dinh chay TOAN BO: cai thu vien, tai du lieu, lam sach, smoke test,
huan luyen thuc nghiem, SHAP, xuat bao cao va slide. Trong terminal chi can:

```powershell
.\CAI_DAT_TU_DONG.cmd
```

Hoac goi truc tiep file setup:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_auto.ps1
```

Neu chi muon cai dat va chuan bi du lieu, dung `.\CAI_DAT_TU_DONG.cmd -SetupOnly`.
Can internet va khoang 15 GB trong cho du lieu, file ZIP va thu vien.

File lenh tim Python 3.12/3.13; neu chua co, cai Python 3.12 bang winget
(neu may co winget). Sau do tao .venv, cai requirements.txt, kiem tra thu vien,
tai CSV.zip, giai nen 5 nhom cua de tai, kiem tra SHA-256,
lay pool 100.000 mau va tao data/ready/clean.csv gom 50.000 mau.
Du lieu da co se duoc doi chieu manifest SHA-256 truoc khi bo qua tai lai.
ZIP tai ve duoc giu tai data/downloads/CSV.zip. Khong tai PCAP.

## Link du lieu

- Trang chinh thuc: https://www.unb.ca/cic/datasets/iotdataset-2023.html
- Cong tai: https://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/

Tai thoi diem 15/11/2026, cong tai hien form dang ky va bao loi may chu.
Khong co link CSV.zip cong khai da xac minh de cam ket tai hoan toan tu dong.
Script se tu tim lien ket CSV.zip neu cong tai cung cap no. Neu cong tai yeu
cau dang ky, ban can hoan tat form tren trinh duyet, lay link truc tiep CSV.zip
va chay trong PowerShell tai thu muc du an:

```powershell
.\CAI_DAT_TU_DONG.cmd -DataUrl "LINK_TRUC_TIEP_CSV_ZIP"
```

Hoac tai file CSV.zip bang trinh duyet, dat vao `data/downloads/CSV.zip`,
roi nhap doi file CMD. Khong dung link trang HTML thay cho link file ZIP.
Link co han dang nhap/cookie co the can tai bang trinh duyet.
## Tu dien form dang ky CIC

Bo cai da co che do tu dien va gui form bang trinh duyet Chromium hien thi.
Neu khong co link ZIP cong khai, chuong trinh hoi thong tin that cua nguoi tai
trong cua so lenh, mo trang CIC, dien form, gui va tim link CSV.zip de tai
trong cung phien dang ky (giu cookie). Khong can tu sao chep link neu luong nay thanh cong.

De khong phai nhap lai, sao chep `download_profile.example.json` thanh
`download_profile.local.json` va dien first_name, last_name, email,
organization, job_title, country bang thong tin cua ban. File local co thong tin
ca nhan, khong gui kem ban chia se. Neu khong co file local, thong tin chi duoc
hoi khi chay va khong luu vao file.

May chu dang loi, CAPTCHA hoac form thay doi co the can ban thao tac trong
trinh duyet. Chuong trinh cho toi da 10 phut de tim link CSV.zip, khong tu vuot
CAPTCHA va khong bao thanh cong khi chua tai duoc file. File lenh tu cai
Playwright va Chromium vao `.browser-cache` khi can.

## Chay toan bo (mac dinh)

```powershell
.\CAI_DAT_TU_DONG.cmd
# Hoac neu can truyen link tai:
.\CAI_DAT_TU_DONG.cmd -DataUrl "LINK_TRUC_TIEP_CSV_ZIP"
```

Neu bi ngat khi giai nen/lay mau, script bao loi thay vi ghi de du lieu cu.
Hay giu lai va kiem tra thu muc dang do truoc khi thu lai.
