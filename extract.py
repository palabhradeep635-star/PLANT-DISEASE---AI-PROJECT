import zipfile 
print('Extracting... please wait') 
z = zipfile.ZipFile('plantvillage-dataset.zip', 'r') 
z.extractall('data') 
z.close() 
print('Done!') 
